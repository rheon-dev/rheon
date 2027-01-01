"""Builders that assemble and validate specs for a model bank.

A spec defines one model that a model bank fits per group: its model family, the
columns it reads, and the shared stream settings (clock, decay, groups, weights,
warm-up gates, and diagnostics). Every builder returns a plain JSON-serializable
dict with the same structure as a ``[[specs]]`` entry in the command line's TOML
config. Pass a list of specs to :class:`rheon.polars.ModelBank`, the Polars
``rheon`` namespaces, or the ``rheon`` command line.

Use the builders in this module to construct specs. Hand-written dicts are
validated by the same rules when used, but only a builder catches misspelled
keywords at call time.

.. rubric:: The stream parameters

Every builder accepts these shared parameters after its own model-specific
parameters. See `What every spec takes
<https://github.com/rheon-dev/rheon/blob/main/docs/MODELS.md#what-every-spec-takes>`_
for guided examples.

``targets``, ``features``
    Column names read from each row. Targets are the columns a model predicts,
    and features are the input columns read from the same row. A model with no
    target (``ew_cov``, ``ewm_moments``, ``kmeans``, ``gmm``, ``micro``,
    ``pca``, ``deco``, ``bocpd``, ``corrchange``, ``hmm``, ``rcov``,
    ``half_space_trees``, and ``random_cut_forest``) takes ``features`` alone
    (``hmm`` also accepts one name in ``targets`` for Markov-switching
    regression). ``bandit`` takes ``features``, ``reward``, and ``arm``;
    classifiers (``ew_class``, ``hoeffding_tree_classifier``,
    ``amf_classifier``, ``hat_classifier``, ``sgt_classifier``,
    ``arf_classifier``, ``knn_classifier``, ``multinomial``, ``ordinal``,
    ``online_bagging_classifier``, and ``online_boosting_classifier``) take
    ``features`` and ``label``; ``online_bagging`` and ``online_boosting`` wrap
    an existing spec; and ``audit`` takes ``columns`` alone. ``holt``,
    ``seqtest``, ``hawkes``, ``dcc``, ``realized``, ``power_variation``,
    ``tdigest``, ``ddsketch``, ``spectral``, ``dist_fit``, and
    ``dynamic_factor`` take no features and read their targets alone (while
    ``ar``, ``garch``, ``sarima``, and ``vector_ar`` accept optional
    ``features`` beside ``targets``).

    Compute same-row target transforms (such as a difference or log ratio
    ``(pl.col("price_5m") / pl.col("mid")).log()``) with Polars'
    ``with_columns`` before passing the query to the bank. A
    :func:`rheon.target` entry aliases a column under a custom output name. A
    target can also be a forward-looking window expression from
    :mod:`rheon.polars.ops` with an alias, such as ``(rp.ops.ewm_mean("mid",
    half_life="10s", window_size="1m", reverse=True) -
    pl.col("mid")).alias("fwd")``. The bank holds each row until its forward
    window closes and its ``embargo`` clears, then learns the row. When using a
    formula target, set ``embargo`` to cover the longest forward
    ``window_size``, and set ``clock`` if ``group`` is also set. Call
    :func:`rheon.polars.stream.with_windows` with ``like=`` to materialize the
    same formula target as a regular column.
``fit_intercept``
    Whether to include a constant intercept term in front of the features.
    Defaults to ``True``. Setting ``False`` omits the intercept and disables
    feature centering in running-sums fits, fitting through the origin.
``clock``
    Column measuring distance between rows within each group. Defaults to
    ``None``, which treats consecutive non-skipped rows in a group as one clock
    unit apart. A ``Datetime``, ``Date``, or ``Duration`` column defines a
    temporal clock whose clock parameters take durations (see *Clock units*). A
    numeric column defines a clock in its own units; sorting by a feature and
    setting ``clock`` to that feature turns ``half_life`` into a local
    regression bandwidth along that feature.
``half_life``, ``lam``
    Exponential decay along the clock. ``half_life`` is the elapsed clock
    distance over which a learned row's weight halves, in clock units. ``lam``
    is the equivalent per-clock-unit factor ``0.5 ** (1 / half_life)``. Set
    ``half_life=float("inf")`` (or ``lam=1.0``) to disable decay. Passing a list
    for ``half_life`` fits one instance (a separate state for each half-life) in
    parallel.
``gap_cap``
    Maximum clock step between two consecutive learned rows, in clock units.
    Required whenever ``clock`` is set; must be finite and greater than ``0``.
    Caps the clock step across any pause or run of skipped rows so a weekend or
    feed outage never erases history. A step clipped by ``gap_cap`` is a clock
    break: regression fits keep what they learned and decay by ``gap_cap``,
    while positional lag buffers and window operators start over (``ew_cov`` and
    ``marginal`` clear lagged co-moments; ``rcov`` and ``corrchange`` clear
    their rings). A clock break does not release rows held by ``embargo``.
``restart_after_step_back``
    Threshold in clock units that distinguishes a late row from a clock reset
    when a group's clock steps back. Requires ``clock``. When unset (the
    default), every step back is handled by ``on_step_back`` (raising an error
    or skipping the row). When set, a step back no larger than this threshold is
    treated as a late row under ``on_step_back``, while a strictly larger step
    back resets that group's model; ``0`` resets on every step back. Applies
    only during learning; ``predict`` never learns and serves from the current
    state regardless of clock order.
``on_step_back``
    Policy for late rows whose clock steps back within a group: ``"error"`` (the
    default) or ``"skip"``. Requires ``clock`` when set to ``"skip"``. Under
    ``"error"``, any step back not triggering a reset refuses the entire chunk
    before learning from it. Under ``"skip"``, stale rows are skipped for that
    group only: their output fields are all null, the group's clock and state
    stay untouched, the rows never enter an ``embargo`` or ``label_clock``
    buffer, :meth:`~rheon.polars.ModelBank.summary` counts them in
    ``clock_backwards``, and one :class:`~rheon.ReadinessWarning` summarizes any
    skipped rows in the chunk.
``session``, ``session_gap``
    Session-boundary controls for streams split into trading days or similar
    spans. ``session`` names the column whose value changes at each boundary.
    ``session_gap`` is the clock step applied when ``session`` changes, in clock
    units (finite and at least ``0``, still capped by ``gap_cap``), or
    ``"reset"`` to clear the model's state at each new session.
``weight``
    Column of non-negative row weights. Defaults to ``None``, giving every row
    weight ``1``. A weight-``0`` row receives a prediction without learning or
    advancing the clock, so the next row decays as if it were absent. A null
    weight skips the row. ``seqtest`` and ``audit`` refuse ``weight``, and
    ``rcov`` accepts only weights of ``0`` and ``1``.
``min_weight``
    Minimum ``weight_sum`` a model must accumulate before emitting predictions,
    in ``weight_sum`` units (not row counts); the default, a count of rows, is
    read on Kish's size instead, as below. The model still learns from every
    warm-up row while predictions are withheld. Must be finite and at least
    ``0``. A list sets one threshold per target.

    Models that track a weight per target (``ewridge``, ``lasso``, ``kalman``,
    ``huber``, ``quantile``, ``expectile``, ``glm``, ``holt``, ``ar``, ``sgd``,
    ``pa``, ``ftrl``, ``fm``, ``tobit``, ``rls``, ``garch``, ``realized``, ``power_variation``,
    ``tdigest``, ``ddsketch``, ``spectral``, ``isotonic``,
    ``hoeffding_tree_regressor``, ``amf_regressor``, ``hat_regressor``,
    ``sgt_regressor``, ``amrules``, ``arf_regressor``,
    ``online_bagging_regressor``, ``knn_regressor``, plus ``ew_class``,
    ``hoeffding_tree_classifier``, ``amf_classifier``, ``hat_classifier``,
    ``sgt_classifier``, ``arf_classifier``, ``online_bagging_classifier``,
    ``online_boosting_classifier``, ``knn_classifier``, ``multinomial``, and ``ordinal`` on
    their labeled rows, and ``marginal`` per target) check each target against its own decayed
    weight (or window weight under a hard window). ``rls`` learns only from rows
    where all targets are non-null, so its targets share equal weights. All
    other models check the shared ``weight_sum``, and the emitted ``weight_sum``
    field is always the shared weight. In ``rcov``, ``min_weight`` gates each
    closed group's ``rcov`` and ``rcorr`` on its count of unit-weight returns,
    and each row's ``spot_cov`` fields on ``weight_sum``.

    A default that counts rows (one per unknown, or the feature count plus
    one, in the table below) is compared, when ``min_weight`` is left out,
    with Kish's effective size ``(Σw)² / Σw²`` of the same rows (decayed,
    inside the window under one, each target's own where the model keeps
    one), not with ``weight_sum``. Multiplying every weight by a constant
    then moves no ``min_weight`` gate (nor ``glm``'s identification gate,
    which reads the weights, and its ``ridge``, at their own mean), and with
    unit
    weights and no decay the size is the row count, so the gate opens on the
    row the weight opens it on. Under decay with unit weights the size is at
    least ``weight_sum`` (``quantile``'s is the smaller of Kish's size and
    the decayed count, so the weight). Under weights with a heavy tail, one
    row far heavier than the rest holds the size near 1 while it lasts. A
    ``min_weight`` that is given is compared with ``weight_sum``, in its
    units, and ``weight_sum`` reports the weight either way.

    ``rls`` keeps the floor beside its default noise gate, which counts the
    rows since the fit started and stays open once passed. The floor reads the
    weight the fit still holds, so it can withhold again after a gap of many
    half-lives, which leaves a quarter row a coefficient. A linear-Gaussian
    ``kalman`` sets none under the same gate: its weight fades at
    ``half_life``, the noise estimate's memory, not at the coefficients'
    ``coef_half_life``. With the gate off, under
    ``error_inflation_form = "per_row"``, or on a nonlinear filter it takes
    the floor of one row per unknown.

    The default depends on the model:

    .. list-table::
       :header-rows: 1
       :widths: 45 55

       * - the default
         - models
       * - one per unknown: the features, and the intercept when there is
           one
         - ``rls``, ``lasso``, ``huber``, ``quantile``, ``expectile``,
           ``sgd``, ``pa``, ``ftrl``, ``glm``, ``fm``
       * - the feature count plus one (1 for ``holt``)
         - ``ew_cov``, ``ew_class``, ``kmeans``, ``micro``, ``holt``
       * - 3
         - ``marginal``, ``deco``
       * - 1
         - ``bocpd``
       * - 0, each having a gate of its own or nothing to gate
         - ``ewridge``, ``kalman``, ``seqtest``, ``rcov``, ``hmm``, ``corrchange``,
           ``audit``, ``hawkes``, ``garch``, ``dcc``, ``realized``, ``pca``,
           ``power_variation``, ``tdigest``, ``ddsketch``, ``ewm_moments``,
           ``ar``, ``spectral``, ``sarima``, ``gmm``, ``isotonic``, ``krls``,
           ``knn_regressor``, ``knn_classifier``, ``vector_ar``, ``dependence``,
           ``hoeffding_tree_classifier``,
           ``hoeffding_tree_regressor``, ``amf_classifier``, ``amf_regressor``,
           ``hat_classifier``, ``hat_regressor``, ``sgt_classifier``,
           ``sgt_regressor``, ``amrules``, ``arf_classifier``, ``arf_regressor``,
           ``bandit``, ``dist_fit``, ``half_space_trees``, ``random_cut_forest``,
           ``dynamic_factor``, ``multinomial``, ``tobit``, ``ordinal``
       * - the base's own, which the wrapper holds (its members hold none)
         - ``online_bagging_classifier``, ``online_bagging_regressor``,
           ``online_boosting_classifier``

``emit_target_weight``
    Write ``weight_sum_<target>`` per instance beside ``weight_sum``, showing
    the exact per-target weight checked by ``min_weight`` (using the same
    before-row convention as ``weight_sum``). Defaults to ``False``. Useful when
    null targets cause ``withheld_reason="below_min_weight"`` even though the
    shared ``weight_sum`` exceeds ``min_weight``. Equals ``weight_sum`` in
    ``seqtest``, ``hawkes``, and ``dcc``. Refused on models with no target and
    on ``marginal``.
``outlier_threshold``
    Distance, in scales, past which a row is learned at less than its weight;
    a finite number above ``1``. Defaults to ``None``, learning every row at
    its own weight. A target's distance is its residual from the model's own
    prediction, made before the row is learned, over the decayed root mean
    square of the residuals before it, each counted at its row's weight times
    the decayed weight of the rows before that one, since the first residuals of
    a fit measure how little it has learned. A feature's distance is from the
    decayed mean of its values, over their decayed standard deviation. Each
    value enters those sums no farther out than its own limit, so one wild value
    does not widen the range it was judged by.

    .. code-block:: text

        factor of a value = min(1, (limit / distance)^2)
        weight learned at = weight * (least factor over the row's features)
                                   * (least factor over the row's targets)

    The two multiply because a row far in a feature is far in its residual too:
    under the product, what the row adds to the fit falls as the value grows.

    While few rows are in the range, the limit is wider than
    ``outlier_threshold`` scales, as Student's t is wider than a normal, so no
    count of rows is waited for. No value is changed, and each prediction is
    made from its row as given. ``weight_sum``, ``min_weight``, and the residual
    diagnostics follow the weight a row was learned at.

    What it does not hold back:

    - A wild target on a row up to and including the first one predicted: there
      is no earlier residual to judge it by. :func:`sgd` guards those rows by
      ``start_outlier_threshold``, under its quantile and epsilon-insensitive
      losses.
    - A wild value among about the first ten rows of a range: its limit is still
      too wide, and stays so for the length of the memory, which without a decay
      is the stream.
    - The same again where the ranges start over: after a clock gap that leaves
      under about one row of memory, and after a restart of the fit itself.
    - A wild value read back as a lag or a state (``ar``, ``sarima``,
      ``vector_ar``, ``dynamic_factor``): the rows after it are predicted from
      it, and it leaves a small bias.
    - A wild target on the row that opens a rule of ``amrules``, or on the row
      of ``isotonic`` with the lowest or highest feature: a level read from that
      row alone, whatever it weighs.
    - A wild target on a row that meets an empty window, under
      ``window_size``: an empty window predicts nothing, whatever prior the
      model has, so there is no prediction to judge the target by. A row held
      back by a delay meets the window as it was just before the row that
      releases it.
    - Another spec's fit, through ``prior_from``: set the option on both.

    ``5`` is a guard against wild values: it touches 1 normal value in 1.7
    million, and caps at most 4% of the memory, since values that far out in
    more of it widen the range until they are inside. ``3`` touches 0.27% of
    normal values and caps at most 11%; a level a million scales away then
    takes three memories to be believed. The ranges age at the model's own
    ``half_life``, or with its window. A new group, a reset and a new session
    under ``session_gap="reset"`` start with none.

    Models whose loss already bounds a far target (``huber``, ``quantile``, and
    ``sgd`` under those two losses),
    classifiers, and count losses (``glm`` under ``family="negative_binomial"``,
    ``sgd`` under ``loss="poisson"``) judge the features alone. Where only the
    features hold a row back and the loss grows with the square of the fit's
    distance from the label (``ordinal`` under ``link="probit"``, ``tobit``
    where the fit is past a censoring limit, the covariances of ``ew_class``), a
    far value is learned as the same row would be with the value at its limit:
    bounded, and no smaller as the value grows. A threshold of ``3`` leaves
    about half of what ``5`` does.

    Refused, with the reason, where less weight does not hold a far value back:
    ``glm`` except under ``family="binomial"`` and
    ``family="negative_binomial"`` (neither with ``link="identity"``),
    ``kalman`` except under ``family="gaussian"`` and ``family="binomial"``, and
    ``ordinal`` under ``link="cloglog"``, since a far feature moves their means
    exponentially or to the edge of their range; ``amf_regressor`` and
    ``amf_classifier``, whose cells take the first row in them at any weight.
    Refused too on models where a far value is what they measure or look for
    (volatility, covariance, quantile sketches, clustering, anomaly scores,
    change points).

    A grid of penalties or feature sets has one weight a row, which the grid
    point of the least squared error so far decides, so with the option on a
    grid point's fit need not equal the same spec fitted alone.
    :meth:`~rheon.polars.ModelBank.summary` counts the rows learned at less than
    their weight, and the weight taken from them.
``outlier_features``
    Whether ``outlier_threshold`` judges the features as well as the targets.
    Defaults to ``True``. ``False`` judges the targets alone, and is refused
    where the features are all a model has to judge. A far feature is then held
    back through its row's residual alone: the row is learned as the same row
    would be with the value brought in until its residual is at its limit,
    bounded, and no smaller as the value grows. Where the residual stays small
    (``tobit`` past a censoring limit) nothing holds it back.
``min_settled_frac``
    Minimum ``settled_frac`` required before emitting predictions, in
    ``[0, 1)``. Defaults to ``0`` (off), because weighted-mean fits are already
    unbiased on stationary streams. Setting ``0.5`` withholds predictions for
    one half-life and ``0.75`` for two. Requires a finite ``half_life`` or
    ``lam < 1``. In ``marginal``, withholds ``corr``, ``beta``, ``t_stat``,
    ``t_stat_serial``, and split summaries in the output table.
``max_error_inflation``
    Upper bound on expected prediction-error inflation from estimation noise,
    ``sqrt(1 + estimation variance / noise)``, accepted by ``ewridge``, ``rls``,
    ``kalman``, ``lasso``, ``glm``, ``tobit``, ``ar``, ``vector_ar``, and
    ``hawkes``. Must exceed ``1``; set to ``float("inf")`` to disable.
    Predictions are withheld whenever the inflation factor is at or above this
    limit:

    .. code-block:: text

        ewridge   sqrt(1 + edf / (n_kish - edf - 1))            default sqrt(2)
                  sqrt(1 + max(edf / (n_kish - edf - 1), h(x)))
                                                                under window_size
        rls       sqrt(1 + e / (N - e - 1))                     default sqrt(2), until it opens
        lasso     sqrt(1 + df / n_kish)                         off unless set, per path point
        kalman    sqrt(1 + e / (N - e - 1))                     the same, linear-Gaussian
        glm       sqrt(1 + W(η̂(x)) ρ x̃'(G+P)⁻¹x̃)               off unless set, per row
        tobit     sqrt(1 + max(q / (n_g - q - 1), 2 R_Tobit))   default sqrt(2)

    Here ``edf`` is effective degrees of freedom at the last solve (at most
    ``k_total``), ``df`` is the active coefficient count plus intercept, and
    ``n_kish`` is Kish's effective sample size. For ``ewridge``, ``ar``,
    ``vector_ar``, and ``hawkes``, the default ``"bound"`` form bounds
    unseen-row error variance across arbitrary weight profiles (infinite
    when ``n_kish <= edf + 1``); at the default ``sqrt(2)`` it serves a row
    once ``n_kish`` exceeds ``2 edf + 1``. Under
    ``window_size``, ``ewridge`` also checks the row's own leverage ``h(x)``
    so out-of-span rows stay withheld. A memory whose ``n_kish`` can never
    pass ``2 edf + 1`` keeps every row withheld, and the bank says so before
    the first row where that is certain. On ``rls`` and a linear-Gaussian
    ``kalman`` the bound is a start gate: ``N`` counts the rows learned since
    the fit started, each for ``min(1, w / w̄)`` with ``w̄`` the decayed mean
    weight and none of them aged (at most the sum of ``min(w, w̄)`` over the
    mean weight now, so rows far lighter than those after them stop
    counting; or Kish's size of the rows the fit holds, where larger), ``e``
    counts the coefficients they have determined (at most ``k_total``, the
    prior's share taken off), and once the ratio is under the limit the gate
    stays open until a reset starts the fit again. A given
    ``max_error_inflation`` sets the limit of the same
    gate. ``glm``, and ``kalman`` under ``error_inflation_form =
    "per_row"``, evaluate exact per-row inflation from their working Fisher
    information or posterior, and ``tobit`` combines its Fisher-equivalent
    scale sample count ``n_g`` with its row-level predictive Tobit KL
    divergence ``R_Tobit`` (:func:`tobit`). Because the gate reads ``n_kish``,
    unequal row weights or extra features extend warm-up automatically.
``error_inflation_form``
    Selects the noise-gate statistic and initial residual-scale convention for
    ``ewridge``, ``ar``, ``vector_ar``, and ``hawkes``: ``"bound"`` (the
    default) or ``"in_sample"``. On ``rls`` it selects the gate's statistic
    alone, ``"bound"`` (the default) or ``"in_sample"``,
    ``sqrt(1 + k_total / n_kish)``; on a linear-Gaussian ``kalman``,
    ``"bound"`` (the default) or ``"per_row"``, ``sqrt(1 + z' P⁻ z / R)`` at
    each row. A given ``max_error_inflation`` is read on the chosen form. The
    per-row form counts the coefficients' drift as well as their sampling
    error, about twice ``rls``'s ratio on the same fit once settled, so one
    threshold does not mean the same on both. Those two other forms gate
    every row, not the start alone. Under ``"bound"``, the gate uses
    ``sqrt(1 + edf / (n_kish - edf - 1))``, the first solve waits until
    ``n_kish`` reaches the coefficient count (invariant to weight scale), and
    ``sigma`` deflates each warm-up residual by its row's
    ``eps = sqrt(1 + p / (n_kish - p - 1))`` before folding ``S``, reporting
    ``eps * sqrt(S)`` for predictive scale while ``se_coef`` uses ``sqrt(S)``.
    Under ``"in_sample"``, the gate uses ``sqrt(1 + edf / n_kish)``, the first
    solve waits on weight sum, and ``sigma`` folds raw residuals. Under
    ``prior_weight``, the gate always uses ``sqrt(1 + edf / n_kish)`` and raw
    residual folding because the prior stabilizes early solves.
``emit_error_inflation``
    Write ``error_inflation_<slot>`` per row in ``ewridge``, ``rls``,
    ``kalman``, ``glm``, and ``tobit``, giving the row-specific error-inflation factor
    ``sqrt(1 + h(x))``. Defaults to ``False`` because each row requires an extra
    triangular solve or quadratic form. Refused on ``lasso``.
``coef_every``, ``max_rows_between_coefs``
    Schedule for writing the ``coef`` list field (and ``support_coef`` /
    ``se_coef`` when present). ``coef_every`` writes whenever the stepped
    clock has advanced by at least that amount since the previous write, in
    clock units (``0`` writes on every row). ``max_rows_between_coefs`` writes
    after that many accepted non-zero-weight rows (including null-target rows).
    When both are set, whichever triggers first writes. Setting either makes
    ``coef`` chunk-invariant. When both are omitted (the default), ``coef`` is
    written on each group's last accepted row in every chunk; ``predict`` always
    uses that per-chunk convention. Refused on models that emit no coefficients.
``embargo``
    Fixed delay in clock units (or group rows when ``clock`` is unset, counting
    skipped rows) between predicting a row and learning from its target. Use it
    when targets are forward-looking quantities over ``h`` clock units so future
    values never leak into intervening predictions. Held rows release once the
    clock has advanced by at least ``embargo`` (checked by exact integer
    nanosecond or exact subtraction differences, never ``p + embargo``). Clock
    breaks do not release held rows early; resets drop them. Weight-``0`` rows
    are neither held nor allowed to release held rows, predicting from rows
    already learned. Held rows share the group's ``max_state_bytes`` budget
    unless bounded explicitly by ``max_held_rows``; exceeding the cap refuses
    the chunk. Refused beside ``held_overflow="drop_oldest"``.
``label_clock``, ``max_held_rows``, ``held_overflow``
    Per-row target-arrival controls for streams where each target becomes known
    at its own time. ``label_clock`` names a column (matching ``clock``'s dtype)
    giving each row's known time; a list is accepted only when every element
    names the same column. Each row is predicted at arrival and held until the
    first positive-weight row reaches or passes its ``label_clock``. Learning
    runs in known-time order, while decay and hard windows (``window_size``)
    still measure each row's age from its own arrival clock; a target that
    arrives after its row is already ``window_size`` old is not learned and is
    counted in :meth:`~rheon.polars.ModelBank.summary`'s
    ``labels_outside_window``. Weight-``0`` rows are neither held nor allowed to
    release held rows. A null ``label_clock`` predicts the row without holding
    it (counted in ``labels_missing``). A ``label_clock`` earlier than its row's
    clock is refused.

    ``max_held_rows`` caps buffered rows per group. When full,
    ``held_overflow="refuse"`` (the default) refuses the chunk, while
    ``"drop_oldest"`` drops the earliest-arriving held row (counted in
    ``labels_dropped``). Refused beside ``embargo``, formula targets,
    ``group_close``, ``session``, and ``drift_action="reset"``, and on models
    whose predictions depend directly on the newest learned row or lag ring
    (``holt``, ``kalman``, ``hmm``, ``micro``, ``hawkes``, clocked ``bocpd``,
    ``ar``, ``vector_ar``, ``sarima``, ``garch``, and ``dcc``).
``group``, ``group_close``, ``group_idle``, ``group_close_on``
    Per-group state partitioning and eviction. ``group`` names the column
    identifying independent groups, each fitted by its own model.
    ``group_close`` frees closed groups and records their summaries for
    :meth:`rheon.polars.ModelBank.closed_groups`: ``"monotone"`` closes any
    group key below the largest key seen so far (requiring non-decreasing group
    keys), ``"session"`` closes a session span whenever ``session`` changes,
    ``"idle"`` closes a group the clock has left behind, and ``"flag"`` closes
    a group at a row its ``group_close_on`` column flags. A list names several
    rules, such as ``["session", "idle"]``; ``"monotone"`` stands alone.
    Without ``group_close``, every group key seen stays in memory unless
    removed with ``drop_groups``.

    Under ``"idle"``, a group closes at the first row of weight above ``0``,
    of any group of the spec, whose clock is more than ``group_idle`` past the
    group's last row of weight above ``0``; ``group_idle`` is in clock units,
    or a duration on a temporal clock, compared as a difference of clocks
    (exact nanoseconds on a temporal clock). The closed row takes that row's
    place in :meth:`~rheon.polars.ModelBank.closed_groups`, and every later
    row of the group, weight ``0`` included, starts a fresh model: the output
    is what calling ``drop_groups`` just before that row gives. The spec's
    rows of weight above ``0`` must therefore be in clock order across its
    groups, ties allowed: a row behind the newest clock the spec has read is
    refused by row. A row of weight ``0`` is not held to the order, closes no
    group and keeps none alive, so a group that has had only such rows since
    it closed is never closed again. To keep a quiet group alive, feed it a
    row of weight above ``0`` with a null target. Requires ``clock``; refused
    beside ``restart_after_step_back`` and ``on_step_back="skip"``, which the
    order rule leaves nothing to do.

    Under ``"flag"``, ``group_close_on`` names a ``Boolean`` column: a row of
    weight above ``0`` that holds true there is predicted and learned, then its
    group closes, with that row as the closed row's place in
    :meth:`~rheon.polars.ModelBank.closed_groups`, and the group's later rows
    start a fresh model: the output is what calling ``drop_groups`` just after
    that row gives. False and null close nothing. A flag on a row of weight
    ``0`` closes nothing, since such a row learns nothing, and is counted in
    ``summary()``'s ``close_flags_ignored``; to settle a group with no last
    observation, flag a row of weight above ``0`` with a null target. The flag
    reads each group's own rows alone, so it asks no order across groups;
    :meth:`~rheon.polars.ModelBank.skip_learned` needs ``"idle"`` beside it.
the diagnostics
    Optional per-row diagnostic switches and their settings: ``emit_sigma``,
    ``emit_zscore``, ``emit_se_coef``, ``emit_selected``, ``emit_averaged``,
    ``average_eta``, ``selection_half_life``, ``emit_metrics``,
    ``metric_quantiles``, ``conformal``, ``conformal_rate``,
    ``conformal_symmetric``, ``emit_conformal_p``, ``conformal_p_window_rows``,
    ``conformal_p_window_size``, ``resid_quantiles``, ``emit_autocorr``,
    ``resid_autocorr_lag``, ``emit_drift``, ``drift_delta``,
    ``drift_threshold``, ``drift_action``, ``drift_kind``, ``drift_options``,
    ``emit_calibration``, ``emit_spiegelhalter``, ``calibration_half_life``,
    ``emit_breaks``, ``breaks_half_life``, ``emit_robust_se``,
    ``robust_se_half_life``, ``robust_se_lags``, ``robust_se_span``,
    ``robust_se_types``, ``emit_specification``, ``emit_arch_lm``,
    ``arch_lm_lags``, ``emit_white``, ``white_interaction_terms``,
    ``specification_half_life``, ``ljung_box_lags``, ``horizon_rows``,
    ``horizon_span``, ``hac_kernel``, ``emit_tails``, ``tails_half_life``,
    ``emit_influence``, ``emit_cooks_distance``, ``emit_dfbetas``,
    ``influence_half_life``, ``emit_feature_health``,
    ``feature_health_half_life``, ``feature_ks_window_rows``,
    ``feature_ks_recent_rows``, ``feature_ks_window_size``,
    ``feature_ks_recent_span``, and ``emit_clocks``.

    Models without residuals refuse every residual diagnostic by name (keeping
    ``emit_clocks``). Each ``*_half_life`` sets that diagnostic's own decay in
    clock units (``inf`` disables decay). When omitted,
    ``calibration_half_life`` defaults to four times the fit's memory, and all
    other diagnostic half-lives default to the fit's memory (the instance's
    half-life, the Kish-equivalent half-life under a hard window, or the
    shortest finite ``coef_half_life`` in ``kalman``). Diagnostics fold a row
    once the instance is ready (past its gates, at least ``0.95`` on
    ``settled_frac`` for the longest finite model memory, and past online scaler
    warm-up in standardizing ``sgd`` or ``pa``), except ``break_wald`` and
    feature-health diagnostics, which read features and targets directly on
    every row.

    For overlapping forward targets, declare ``horizon_rows`` (row horizon;
    defaults to ``ceil(embargo)`` without a clock) or ``horizon_span`` (clock
    horizon; defaults to ``embargo`` with a clock, or ``0`` to turn off). Under
    a declared horizon, long-run variance diagnostics use ``hac_kernel``:
    ``"truncated"`` (default, weight ``1`` inside the horizon and ``0`` beyond,
    floored by Bartlett at twice the horizon for positive semi-definiteness),
    ``"bartlett"`` (triangular weight ``max(0, 1 - |dt| / B)``), or
    ``"trapezoid"`` (flat ``1`` inside the horizon, tapering to ``0`` at
    ``B = 2 * horizon``). Explicit ``robust_se_lags`` or ``robust_se_span``
    always uses Bartlett weights. ARCH LM, White's test, and Spiegelhalter's
    test require independent residuals and are refused under a clocked horizon,
    where ``ljung_box`` emits null with a readiness warning. See
    `docs/DIAGNOSTICS.md
    <https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md>`_ for
    thresholds, costs, and recipes.
``max_state_bytes``
    Per-group memory ceiling in bytes for models and diagnostics with bounded
    buffers (such as ``robust_se_types``, ``hawkes``, ``corrchange``, ``audit``,
    hard windows, and ``embargo`` buffers). Emits one
    :class:`~rheon.ReadinessWarning` past half the cap and refuses the spec or
    chunk past the full cap. Refused on specs with no bounded-state component.
    Bounded above by the bank's ``max_total_bytes`` (default 1 GiB; pass a
    higher ``max_total_bytes`` or ``float("inf")`` to raise the bank-wide limit).

``standardize``, which eleven models take, defaults to ``False`` in ``ewridge``,
``huber`` and ``quantile``, and to ``True`` in ``kalman``, ``sgd``, ``pa``,
``ftrl``, ``kmeans``, ``micro``, ``expectile`` and ``glm``. Each builder documents
what it scales; ``glm`` also accepts ``None`` to scale each slope's penalty by
the feature's uncentered mean square.

.. rubric:: Clock units

Every parameter measured in clock units uses a numeric value or a duration,
determined by ``clock``:

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - the clock
     - a clock parameter is
     - for example
   * - none
     - a number of rows
     - ``half_life=500``
   * - a numeric column
     - a number of the column's own units
     - ``half_life=600`` on a clock in seconds
   * - a ``Datetime``, ``Date`` or ``Duration`` column
     - a duration
     - ``half_life=pl.duration(minutes=10)``

A duration can be a column-free Polars expression
(``pl.duration(minutes=10)``), a ``datetime.timedelta``, or a Polars duration
string such as ``"10m"`` or ``"1h30m"`` using fixed units (``ns``, ``us``,
``ms``, ``s``, ``m``, ``h``, ``d``, ``w``). Calendar units without fixed length
(``"1mo"``, ``"1q"``, ``"1y"``) are refused. Specs store durations as strings
(matching the command line's TOML format), and half-life grids tag instances
with that text (for example ``@h10m``). ``0`` and ``inf`` (or ``"inf"``) are
unitless and allowed beside durations.

The clock parameters are ``half_life``, ``gap_cap``, ``restart_after_step_back``,
``session_gap``, ``coef_every``, ``embargo``, ``group_idle``, ``drift_threshold``,
``conformal_p_window_size``, ``feature_ks_window_size``,
``feature_ks_recent_span``, ``horizon_span``, ``robust_se_span``, and each
diagnostic's ``*_half_life``, together with model-specific parameters
``window_size``, ``snapshot_every``, ``solve_every``, ``ew_cov``'s
``pca_every``, ``micro``'s ``prune_every``, ``long_half_life``,
``select_half_life``, ``coef_half_life``, ``revert_half_life``,
``trend_half_life``, ``holt``'s ``seasonal_half_life``, ``damping_half_life``,
and ``period``, ``huber_scale_half_life``, ``hawkes``' ``kernel_half_lives``,
``garch``'s ``warm_span``, ``dcc``'s ``warm_span`` and ``margin_warm_span``,
``spectral``'s ``periods`` and ``spacing``, ``glm``'s and ``expectile``'s
``refit_span``, ``kmeans``' ``warm_span``, ``update_every``, and
``split_merge_every``, ``realized``'s and ``power_variation``'s
``window_size``, ``ewm_moments``' ``lag_tolerance`` (and inline lags like
``"x@5m"``), ``hmm``'s and ``bocpd``'s ``warm_span``, ``bocpd``'s ``hazard``,
``corrchange``'s ``permute_every`` and ``monitor_span``, ``audit``'s
``distinct_window_size``, ``huber``'s and ``sgd``'s ``huber_refit_span``,
``quantile``'s ``quantile_refit_span``, ``dependence``'s ``bin_warm_span`` and
``rank_every``, ``marginal``'s ``bin_warm_span`` and ``bin_refit_span``,
``kalman``'s and ``hmm``'s ``smooth_span``, ``rcov``'s ``spot_bandwidth``, and
``holt``'s and ``kalman``'s ``forecast_spans``. Where a row-count counterpart
exists (``warm_rows`` beside ``warm_span``, ``bocpd``'s ``hazard_rows`` beside
``hazard``, ``smooth_lag`` beside ``smooth_span``), passing both is refused.

Mixing temporal clocks with plain numbers, numeric clocks with durations, or
both forms in one spec is refused. Per-clock-unit rate parameters (``lam``,
``kalman``'s ``q``, and ``hawkes``' ``kernel_decays``) have no duration form and
are refused on temporal clocks; pass the corresponding half-life duration
instead.

Temporal clocks are read as exact 64-bit integer nanoseconds (covering years
1677 to 2262), and differences between consecutive rows are computed in integer
nanoseconds before conversion to seconds. Thus ``Datetime("ms")``,
``Datetime("us")``, and ``Datetime("ns")`` produce identical fits, and UTC
storage prevents daylight-saving transitions from distorting steps. Clock-scaled
numeric outputs (such as ``holt``'s trend) are in units per second, while
``summary()``, ``groups()``, ``closed_groups()``, and ``emit_clocks`` preserve
the clock column's dtype. ``Time`` columns are refused because time of day wraps
at midnight.

.. rubric:: What a spec writes

A bank appends one output column per spec, named after the spec, holding a
record of named fields per row. Every field except ``coef``, ``support_coef``,
and coefficient standard errors (``se_coef``, ``se_coef_hc0``, ``se_coef_hc2``,
``se_coef_hac``, ``se_coef_cluster``) is computed *before* learning from the
row, keeping all predictions and residual diagnostics strictly out-of-sample.
Coefficient and standard-error fields report the fit *after* learning the row
(or after learning whichever held rows matured on that row under ``embargo``).

A standard regression spec writes (for each target ``<t>``):

``pred_<t>``
    Out-of-sample prediction before learning the row. Null while withheld or on
    a skipped row.
``resid_<t>``
    Observed target minus ``pred_<t>``; null if the target or prediction is
    null.
``weight_sum``
    Accumulated weight before learning the row and before applying the row's
    decay (or inside the hard window under ``window_size``). Equals ``0`` on the
    first row and right after a reset. Under unit weights spaced ``d`` clock
    units apart with decay factor ``lam = 0.5 ** (1 / half_life)``, approaches
    ``1 / (1 - lam**d)``. Measured in weight units rather than row counts; Kish's
    effective sample size ``n_kish`` measures the row count.
``coef``
    Flat ``List(Float64)`` of coefficients after the row, ordered by
    ``(target, grid point)`` slot (matching the ``pred`` fields), with the
    intercept first followed by each feature. Null on rows skipped by
    ``coef_every``. Use :func:`coef_index` to map positions to terms and
    :func:`coef_fields` for unnested names.
``settled_frac``
    Progress toward steady state under decay before this row:
    ``1 - 2 ** (-T / half_life)``, where ``T`` is cumulative decayed clock time
    (``0.5`` at one half-life, ``0.75`` at two). Null when decay is off.
``withheld_reason``
    ``Categorical`` naming why predictions on the row were withheld, or null
    when ready. A ``Categorical`` keeps one compatible dtype across releases
    while avoiding per-row string storage overhead.

    Stream-level checks take precedence in order: ``inherited_label_window``
    (a loaded pre-transition ``label_clock`` hard window draining old entries),
    ``below_min_settled_frac``, ``below_min_weight``, and
    ``above_max_error_inflation``. When all stream gates pass, model-specific
    reasons appear: ``below_warm_rows`` (seeding or initial warm-up rows in
    ``kmeans``, ``hmm``, ``bocpd``, ``kalman``, ``garch``, ``deco``, ``holt``,
    ``ar``, ``vector_ar``, ``sarima``, ``dynamic_factor``, ``tobit``,
    tree/anomaly models, or a nearest-neighbor model whose window holds fewer
    than ``n_neighbors`` rows),
    ``ill_conditioned`` (singular or near-singular system in ``krls`` or
    ``gmm``, or in ``ewridge``, ``huber``, ``quantile``, and ``expectile``
    where the fit is not the loss's own),
    ``unstable_rate`` (legacy ``sgd`` step-rate guard),
    ``not_identified`` (insufficient rank, separation, support, or IRLS fallback
    in ``glm``, ``multinomial``, ``ordinal``, ``tobit``, ``quantile``,
    ``garch``, ``dcc``, ``vector_ar``, ``isotonic``, ``krls``, ``hawkes``,
    ``gmm``, ``sarima``, ``dynamic_factor``, ``ewridge``, spot ``rcov``, or
    ``knn_regressor``'s RBF), ``scale_ratio_moved``
    (``corrchange`` scale shift), ``not_separated`` (``gmm`` or ``pca``),
    ``level_beyond_sample`` (``tdigest`` or ``ddsketch`` extreme quantile),
    ``feature_negative`` (negative feature in ``garch``/``gjr``, or a negative
    count under ``ew_class``'s multinomial or complement likelihood),
    ``feature_not_a_category`` (an ``ew_class`` categorical feature outside
    its declared codes),
    ``series_fitted_exactly`` (a ``dynamic_factor`` start whose factors fit one
    series exactly, such as a total beside its parts),
    ``target_not_positive`` (non-positive multiplicative ``holt`` row, which
    still emits its prediction while skipping learning), ``not_converged``
    (unconverged start in ``gmm``, ``garch``, ``dcc``, ``ar``, ``vector_ar``,
    ``sarima``, ``dynamic_factor``, ``tobit``, or ``dist_fit``),
    ``above_max_state_bytes`` (``gmm`` or ``sarima`` start buffer hitting cap),
    ``outside_link_range`` (``glm`` ``eta`` outside the link domain, or crossed
    ``tobit`` limits), ``on_bound`` (``sarima`` parameter on its boundary, or
    unstable ``dynamic_factor`` start VAR), and ``level_collapsed``
    (``ddsketch`` quantile inside a collapsed bucket).
``support_coef``
    Per-coefficient data share ``1 - ridge * (S^-1)_jj`` in ``[0, 1]`` on
    ``coef`` rows for ``ewridge``, ``huber``, and ``quantile``, measuring how
    much each slope comes from the data rather than ridge shrinkage (``1`` for
    clean features, ``0.5`` for duplicated features, ``0`` for dropped constant
    features, null for the intercept).

Non-regression models write model-specific fields described in each builder's
docstring. See `docs/OUTPUTS.md
<https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md>`_ for the full
catalog, or call :func:`output_fields` on any spec.

A grid writes one set of fields per instance or slot, suffixed. A grid is a
list of ``half_life`` values, a list of ``ridge`` values, two or more
``feature_sets``, or ``lasso`` ``penalties``. Each ``half_life`` creates an
instance suffixed with ``@h<half-life>``. Within an instance, each ``ridge``,
``feature_sets``, or ``penalties`` point creates a slot suffixed after ``__``.
``lasso`` also writes ``penalty_selected_<target>`` per instance, while
``emit_selected`` and ``emit_averaged`` combine across all slots of a target
with no instance suffix:

.. code-block:: text

    pred_{target}{combo}{instance}     combo    = ""             single ridge, no feature sets
    resid_{target}{combo}{instance}             | __r{ridge}      ridge grid
    sigma_{target}{combo}{instance}             | __{set}         feature sets, single ridge
    weight_sum{instance}                        | __{set}_r{ridge}
    settled_frac{instance}                      | __p{penalty}    penalties point
    withheld_reason{instance}
    coef{instance}                     instance = ""             single half-life
    support_coef{instance}                      | @h{half-life}    half-life grid (@h600, @h10m)
    se_coef{instance}                           emit_se_coef
    se_coef_hc0{instance}, se_coef_hc2{instance}, se_coef_hac{instance},
    se_coef_cluster{instance}                   emit_robust_se
    dfbetas{instance}                           emit_dfbetas
    penalty_selected_{target}{instance}         lasso: the path point in force
    weight_sum_{target}{instance}               emit_target_weight: its min_weight's weight
    selected_{target}                           emit_selected: the chosen slot
    pred_{target}__selected                     emit_selected: its prediction
    pred_{target}__averaged                     emit_averaged

**Field naming follows one stable grammar.** Left to right, each name carries
its kind (``pred``, ``abs_resid``, ``lag_corr``), qualifier (``q`` for quantile
level, ``l`` for lag, ``c`` for coverage level), target or column names, grid
point after ``__``, and instance after ``@``. Numbered components glue their
index to the noun (``pc0_var``, ``filtered_state0``, ``coef_cluster0_x1``).

Call :func:`output_index` to inspect every field's parsed metadata instead of
parsing field names manually. Avoid ``__`` and ``@`` in target names and
feature-set labels if downstream code splits field names on those delimiters.

Below, ``<slot>`` stands for ``<target>`` plus its grid-point and instance
suffixes. Diagnostic switches add:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - switch
     - fields
     - what they hold
   * - ``emit_sigma``
     - ``sigma_<slot>``
     - Exponentially weighted standard deviation of out-of-sample residuals
       (windowed under ``window_size``). Ages on every non-zero-weight row, even
       when a target is null or a readiness gate withholds output, so ``sigma``
       (and diagnostics reading it) never changes with ``min_weight``,
       ``min_settled_frac``, or ``max_error_inflation``.

       Under default ``error_inflation_form="bound"`` on ``ewridge``, ``ar``,
       ``vector_ar``, and ``hawkes``, folds deflated squared residuals
       ``resid^2 / eps^2`` into ``S`` (skipping rows with infinite ``eps``) and
       reports predictive scale ``eps * sqrt(S)``, removing warm-up upward bias
       while matching raw EW residual scale once ``eps`` stabilizes. Under
       ``"in_sample"``, folds raw residuals. Under ``embargo``, uses the
       residual of each row's served prediction.
   * - ``emit_zscore``
     - ``zscore_<slot>``
     - Standardized residual ``resid / sigma``, measuring surprise in units of
       recent prediction spread.
   * - ``emit_error_inflation``
     - ``error_inflation_<slot>``
     - Per-row factor ``sqrt(1 + h(x))``, where ``h(x)`` is the prediction's
       estimation variance divided by noise variance. Large values flag rows
       extrapolating along poorly observed feature directions. Computed as
       ``x' S^-1 x / n_kish`` in ``ewridge``, ``z' A^-1 z * s2 / s1`` in
       ``rls``, and exact ``z' P⁻ z / R`` in ``kalman``. Opt-in because each row
       requires a triangular solve or quadratic form.
   * - ``emit_se_coef``
     - ``se_coef``
     - Coefficient standard errors on ``coef`` rows, in original feature units
       (intercept included). Computed as ``s * sqrt(diag(T M T'))`` in
       ``ewridge`` (conservative, omitting the ridge sandwich),
       ``sigma * sqrt(s2 / s1 * diag(A^-1))`` in ``rls``, and exact posterior
       ``sqrt(diag(T P T'))`` in ``kalman``.

       Under default ``error_inflation_form="bound"`` on ``ewridge`` and ``ar``,
       uses the deflated noise scale ``s = sqrt(S)`` without the next-row
       predictive factor ``eps`` so warm-up parameter errors stay uninflated;
       under ``"in_sample"`` and on ``rls``, ``s = sigma``. Refused on
       ``lasso``, ``huber``, ``quantile``, ``holt``, and gradient models.
   * - ``emit_robust_se``
     - ``se_coef_hc0``, ``se_coef_hc2``, ``se_coef_hac``, ``se_coef_cluster``
     - Sandwich standard errors ``(B + P)^-1 M (B + P)^-1`` at
       ``robust_se_half_life`` on ``coef`` rows for ``ewridge``, ``rls``,
       ``huber``, and ``quantile``, where ``B`` is the EW Gram and ``P`` carries
       the model's ridge or prior penalty at the sandwich's weight.

       Select forms with ``robust_se_types`` from ``"hc0"`` (default),
       ``"hc2"``, and ``"cluster"``. ``se_coef_hc0`` uses out-of-sample
       residuals ``e`` (matching HC3 in MacKinnon-White taxonomy);
       ``se_coef_hc2`` divides ``e`` by ``error_inflation`` to remain unbiased
       under decay and ridge (refused on ``huber`` and ``quantile``).
       ``se_coef_hac`` adds Newey-West lag terms up to ``robust_se_lags`` (or
       ``robust_se_span`` / ``hac_kernel`` under a declared horizon; default
       ``2 * horizon_rows``, capped at 64 lags when inferred from ``embargo``).
       ``huber`` and ``quantile`` use their M-estimator scores (``quantile``
       estimates error density at ``0`` via Epanechnikov kernel with
       Hall-Sheather bandwidth, matching statsmodels ``QuantReg(vcov="robust")``).
       ``"cluster"`` (requires ``session``) aggregates scores by contiguous
       session run without small-sample correction. Bounded by
       ``max_state_bytes`` (default 256 KB per group).
   * - ``emit_clocks``
     - ``scored_clock``, ``learned_clock``, ``known_clock``
     - Three audit timestamps placed last in the output column, keeping the
       clock column's dtype (or group row index without a clock): the row's
       prediction clock, the newest positive-weight learned row's clock (null
       before learning or after reset), and the row's known time (null for null
       ``label_clock``, formula targets, or ``predict`` under ``label_clock``).
       Null on skipped rows. Guarantees ``scored_clock - learned_clock`` is at
       least the embargo on every row.
   * - ``emit_selected``
     - ``selected_<t>``, ``pred_<t>__selected``
     - Slot with the lowest EW mean squared out-of-sample residual
       ``S`` among ready slots (as an ``Enum`` in grid order) and its
       prediction. Requires at least two slots per target.

       All slots share one decay ``selection_half_life`` so common row noise
       cancels when comparing slots. Defaults to the geometric mean of finite
       half-lives in the grid (``inf`` if none; the model's half-life on ridge
       or feature-set grids). Set ``selection_half_life="own"`` to rank each
       slot by its own ``sigma`` at its own half-life.
   * - ``emit_averaged``
     - ``pred_<t>__averaged``
     - Exponentially weighted blend of ready slot predictions with weights
       ``exp(-eta * (S / S_best - 1))``, invariant to target scale. Setting
       ``average_eta=float("inf")`` picks the minimum-score slot (splitting
       ties). Defaults to ``eta = R / 2``, where ``R`` is the decayed row count
       of the least-counted slot (``1`` under ``selection_half_life="own"``),
       keeping weights bounded under decay. Null only when no slot predicts.
       Requires at least two slots per target.
   * - ``emit_metrics``
     - ``ic_<slot>``, ``r2_<slot>``, ``hit_rate_<slot>`` (and optional scores)
     - Out-of-sample EW correlation, R² against the running mean, and sign hit
       rate (excluding exact-zero targets or predictions). On logistic ``sgd``,
       ``fm`` or ``ftrl``, emits point-biserial correlation, Brier skill score, and
       0.5-threshold accuracy; on Poisson ``sgd``, ``hit_rate`` is null.

       Pass a list of names to select any subset of ``"ic"``, ``"r2"``,
       ``"hit_rate"``, ``"mae"``, ``"pinball"`` (at ``quantile``'s level or
       ``metric_quantiles``), ``"log_loss"`` (binary probability fits), and
       (with ``conformal``) ``"coverage"``, ``"width"``, and ``"winkler"``.
   * - ``conformal``
     - ``lo_<slot>``, ``hi_<slot>``, ``coverage_<slot>``
     - Adaptive conformal prediction interval ``pred ± m * sigma`` and its EW
       delivered coverage. ``m`` starts at the Gaussian quantile for the target
       coverage and steps by ``conformal_rate * (coverage - hit) * (w / w̄)`` per
       residual, guaranteeing weighted long-run coverage independent of weight
       scale. Null until the first ``sigma``.

       Default ``conformal_rate="auto"`` scales the base ``0.05`` step down by
       ``1 / (1 + 0.1 * g * n)`` under ``embargo`` or ``label_clock`` (where
       ``n`` is EW waiting rows and ``g`` is the folded-normal density) and
       waits until learned targets outnumber waiting rows, preventing burst
       overshoot. Passing a sorted list of coverages writes ``lo_c<lvl>_<slot>``,
       ``hi_c<lvl>_<slot>``, and ``coverage_c<lvl>_<slot>`` with monotone sorted
       bounds. ``conformal_symmetric=False`` tracks separate lower and upper
       signed multipliers for skewed residuals.
   * - ``emit_conformal_p``
     - ``conformal_p_<slot>``
     - Weighted conformal p-value of ``a_t = |resid| / sigma`` against a ring of
       past scores, ``(Σ ω_i 1{a_i >= a_t} + w_t) / (Σ ω_i + w_t)``, invariant
       to weight scale. Ring size is set by ``conformal_p_window_rows`` or
       ``conformal_p_window_size`` (defaults to ``ceil(10 * half_life)`` rows,
       ten half-lives on a clock, or 1,000 rows without decay, shrunk if needed
       to fit ``max_state_bytes``). Null until one score enters the ring.
   * - ``resid_quantiles``
     - ``abs_resid_q<p>_<slot>``
     - Distribution-free EW quantile of ``|resid|`` at each requested level
       ``p``, computed via one decaying DDSketch per slot within ``0.78%``
       relative accuracy. Null until the first residual.
   * - ``emit_autocorr``
     - ``autocorr_<slot>``
     - EW lag-``L`` residual autocorrelation at ``resid_autocorr_lag`` (default
       ``1``, at most ``2^20``) within contiguous runs. Clock breaks and session
       boundaries clear the lag buffer while weights continue decaying on the
       clock.
   * - ``emit_drift``
     - ``drift_<slot>``
     - Boolean flag that is ``True`` on rows where the configured drift
       detector signals a break; ``drift_action="reset"`` also resets the model
       from the next row (behaving like a bank starting with nothing learned on
       subsequent rows; under ``embargo``, queued rows learn on the reset model
       as they mature). Detectors read residuals even on gate-withheld rows.

       Choose the algorithm with ``drift_kind`` and configure it via
       ``drift_options``:

       - ``"page_hinkley"`` (default): sums clock-weighted excess of capped
         standardized residuals ``min(|resid| / sigma, cap)`` (default
         ``cap=4.0``; ``float("inf")`` disables capping) over its EW mean minus
         ``drift_delta`` (default ``0.5``), flagging when the sum rises
         ``drift_threshold`` above its minimum. ``drift_threshold`` is in
         ``sigma`` times clock units (required with ``clock``; without a clock,
         defaults to ``8.0`` at default ``(cap, drift_delta)`` or derives from
         ``drift_options["false_alarm_rate"]`` via the capped half-normal Wald
         exponent). At defaults, Gaussian false-alarm rate is near ``4e-8`` per
         row and Student's t(3) is ``0.1`` to ``1.2`` per 100,000 rows.
       - ``"cusum"``: two-sided tabular CUSUM on ``z_eff``, flagging when either
         running sum exceeds ``drift_threshold`` (``drift_delta`` default
         ``0.5``). By default (``autocorr_adjust=True``), divides ``z`` by the
         AR(1) long-run factor ``sqrt((1 + rho_pos) / (1 - rho_pos))`` using EW
         lag-1 autocorrelation ``rho`` clipped to ``[0, 0.99]``; set
         ``autocorr_adjust=False`` for unadjusted Page CUSUM. Without a clock,
         omitting ``drift_threshold`` derives ``h`` from ``false_alarm_rate``
         (default ``1e-4``, giving ``h ≈ 8.05`` at ``drift_delta=0.5``) via
         Siegmund's two-sided ARL formula.
       - ``"adwin"``: adaptive window on ``|resid|`` (row-counted; options
         ``delta=0.002`` or ``false_alarm_rate``, ``scan_every_rows=32``,
         ``max_buckets=5``, ``grace_period=10``, ``min_window_length=5``,
         ``max_width=1_000_000``, ``range="window"`` or numeric,
         ``restart=True``). Default ``range="window"`` is scale-invariant;
         ``range=1`` matches river's ``ADWIN``.
       - ``"ddm"`` / ``"eddm"``: binary error-rate detectors (row-counted;
         require ``error_above`` or ``error_above_sigma``, refuse
         ``false_alarm_rate``; options ``warm_start=30``, ``drift_sigmas=3`` for
         DDM, ``beta=0.9`` for EDDM).
       - ``"kswin"``: windowed two-sample KS test on ``|resid|`` (row-counted;
         options ``alpha=1e-4`` or ``false_alarm_rate``,
         ``min_effect_size=0.32``, ``stat_size``, ``window_rows``, ``seed=0``,
         ``restart=True``). When ``stat_size`` is omitted, derives
         ``stat_size = max(2, ceil(ln(2 / alpha) / min_effect_size**2))``
         (``97`` at defaults) and ``window_rows = 3 * stat_size`` (``291``),
         achieving distribution-free false-alarm rates near ``4`` to ``8`` per
         100,000 rows across Gaussian, t(3), and AR(1) residuals.

       ADWIN and KSWIN buffers are bounded by ``max_state_bytes`` (default
       256 KB per group across all slots).
   * - ``emit_calibration``
     - ``calibration_slope_<slot>``, ``calibration_intercept_<slot>``,
       ``calibration_wald_<slot>``
     - Mincer-Zarnowitz regression ``y = a + b * pred`` at
       ``calibration_half_life`` (defaults to ``4 * fit memory``) and its
       ``chi2(2)`` Wald test for ``(a, b) = (0, 1)``. Under a declared horizon,
       applies ``hac_kernel`` long-run variance. On quantile fits (``quantile``
       and ``sgd(loss="quantile")``), instead emits
       ``calibration_coverage_<slot>`` (EW fraction below prediction) and its
       ``chi2(1)`` binomial ``calibration_wald_<slot>``.
   * - ``emit_spiegelhalter``
     - ``spiegelhalter_<slot>``
     - Spiegelhalter's (1986) z-statistic for binary probability calibration at
       ``calibration_half_life``. Matches MAPIE when ``half_life=inf``. Accepted
       only by ``ftrl``, ``sgd(loss="logistic")``, ``fm(loss="logistic")``, and
       ``glm(family="binomial")``.
   * - ``emit_breaks``
     - ``studentized_<slot>``, ``cusum_<slot>``, ``cusum_sq_<slot>``,
       ``break_wald_<slot>``
     - Structural-break diagnostics at ``breaks_half_life``. ``studentized``
       transforms ``resid / error_inflation`` through Student's t at Kish
       degrees of freedom onto a standard normal scale. ``cusum`` and
       ``cusum_sq`` track standardized EW mean and variance shifts (accounting
       for level absorption in intercept models, shrunk kurtosis in
       ``cusum_sq``, and ``hac_kernel`` long-run factors under a declared
       horizon). ``break_wald`` computes the exact-variance ``chi2(k)`` Wald
       distance between twin least-squares fits at ``breaks_half_life`` and
       ``4 * breaks_half_life`` (waiting for ``2k`` rows; null when
       ``breaks_half_life=inf``). On a model that decays nothing (``sarima``
       with no ``half_life``, say), requires explicit ``breaks_half_life``.
   * - ``emit_specification``
     - ``ljung_box_<slot>``, ``breusch_pagan_<slot>``, ``ramsey_reset_<slot>``
     - Model-misspecification tests at ``specification_half_life`` and Kish size
       ``n``: ``ljung_box`` tests residual autocorrelation over
       ``ljung_box_lags`` lags (default ``10``; skips overlap lags under
       ``horizon_rows``, null under clocked ``horizon_span``), ``breusch_pagan``
       tests residual heteroskedasticity against features (Koenker form,
       ``chi2(k)``), and ``ramsey_reset`` tests missing curvature via ``pred^2``
       and ``pred^3`` (``chi2(2)``). Under a horizon, ``breusch_pagan`` and
       ``ramsey_reset`` use Newey-West Wald variance.
   * - ``emit_arch_lm``
     - ``arch_lm_<slot>``
     - Engle's (1982) ARCH LM test of squared recursive residuals on
       ``arch_lm_lags`` lags (default ``10``, ``chi2(L)``), sharing
       ``specification_half_life``. Capped at 256 KB per group across slots.
   * - ``emit_white``
     - ``white_<slot>``
     - White's (1980) heteroskedasticity test of squared recursive residuals on
       features, their squares, and pairwise interactions (or squares only when
       ``white_interaction_terms=False``), sharing ``specification_half_life``.
       Capped at 256 KB per group across slots; refused on ``glm`` and
       featureless models.
   * - ``emit_tails``
     - ``skew_<slot>``, ``kurtosis_<slot>``, ``jarque_bera_<slot>``
     - EW skewness, excess kurtosis, and ``chi2(2)`` Jarque-Bera normality
       statistic of recursive residuals at ``tails_half_life``.
   * - ``emit_influence``
     - ``influence_<slot>``
     - Online DFFITS ``(v / s) * sqrt(h)`` measuring how much the row moves the
       fit, sharing ``influence_half_life``. Accepted by ``ewridge``, ``rls``,
       and ``kalman``. Matches statsmodels ``OLSInfluence.dffits`` at the final
       row when unpenalized without decay.
   * - ``emit_cooks_distance``
     - ``cooks_distance_<slot>``
     - Online Cook's distance ``w * e^2 * h / ((1 + h) * p * s^2)`` sharing
       ``influence_half_life`` (16 bytes per slot; weight-``0`` rows evaluate as
       unit weight). Accepted by ``ewridge``, ``rls``, and ``kalman``.
   * - ``emit_dfbetas``
     - ``dfbetas``
     - Per-coefficient DFBETAS ``List(Float64)`` on every row, aligned with
       ``coef`` in original feature units, sharing ``influence_half_life``.
       Accepted by ``ewridge``, ``rls``, and ``kalman``.
   * - ``emit_feature_health``
     - ``spread_ratio_<feature>``, ``mean_shift_<feature>``
     - Per-instance feature stability monitor comparing EW spread and mean at
       ``feature_health_half_life`` against ``4 * feature_health_half_life``
       before each row. A frozen feed drives ``spread_ratio`` toward ``0``; a
       level shift moves ``mean_shift``. Refused when memory is ``inf``.
   * - ``feature_ks_window_rows``, ``feature_ks_recent_rows``
     - ``ks_stat_<feature>``, ``ks_p_<feature>``
     - Row-counted two-sample KS statistic and p-value comparing the oldest
       ``feature_ks_window_rows - feature_ks_recent_rows`` positive-weight
       feature values against the newest ``feature_ks_recent_rows`` before
       learning. Works with ``half_life=inf``; null until
       ``feature_ks_window_rows`` rows arrive. Uses exact lattice p-values up to
       ``2^18`` steps and Stephens' approximation beyond. Ring memory
       ``8 * feature_ks_window_rows * k`` bytes is bounded by
       ``max_state_bytes`` (default 256 KiB).
   * - ``feature_ks_window_size``, ``feature_ks_recent_span``
     - ``ks_stat_<feature>``, ``ks_p_<feature>``, ``ks_n_ref``, ``ks_n_recent``
     - Clock-span two-sample KS test comparing learned rows of age below
       ``feature_ks_recent_span`` against older rows inside
       ``feature_ks_window_size``. Null only when either sample is empty;
       ``ks_n_ref`` and ``ks_n_recent`` report exact sample sizes. Ring memory
       ``8 * k + 32`` bytes per row is checked live against ``max_state_bytes``.

.. rubric:: Errors

Builders raise ``TypeError`` for a non-string name, an unknown keyword, or a
wrong argument type, naming the parameter and expected type::

    spec "m": max_rows_between_coefs must be an int, got float 1.5

Builders raise ``ValueError`` (naming the spec, parameter, and value) for
invalid values or combinations:

- non-positive counts where at least ``1`` is required (``lags``,
  ``cross_lags``, ``resid_autocorr_lag``, ``ljung_box_lags``, ``k``, ``shards``,
  ``gram_threads``, ``max_iter``, ``max_clusters``, ``*_every_rows``,
  ``max_rows_between_*``), negative counts, counts overflowing integer bounds
  (``2^32 - 1`` or ``2^64 - 1``), or ``NaN`` anywhere;
- pre-allocated counts exceeding built-in caps (``n_perm > 2^20``, ``kmeans``
  ``k > 2^16``, ``hmm`` ``k > 2^28``; or without explicit ``max_state_bytes``,
  lags or refit counts past ``2^20``, ``horizon_rows > 2^19``, warm-up buffers
  or ``rcov`` lagged products past 256 MiB);
- ``inf`` on parameters that do not accept infinity (allowed where meaningful,
  such as ``half_life``, ``average_eta``, ``selection_half_life``,
  ``max_error_inflation``, ``window_budget``, diagnostic ``*_half_life``, and
  model parameters explicitly permitting it);
- missing or conflicting decay settings (neither or both of ``half_life`` and
  ``lam`` on decaying models, ``lam`` outside ``(0, 1]``, empty or duplicate
  ``half_life`` grid);
- invalid clock or session settings (``clock`` without ``gap_cap``, non-positive
  or infinite ``gap_cap``, negative or infinite ``session_gap``, ``session``
  without ``session_gap`` unless ``group_close="session"``, ``group_close``
  without ``group`` or beside ``embargo`` or formula targets,
  ``group_close="session"`` without ``session`` or beside ``session_gap``,
  ``"monotone"`` in a list, a word twice, ``"idle"`` without a positive finite
  ``group_idle`` or a ``clock`` or beside ``restart_after_step_back`` or
  ``on_step_back="skip"``, ``group_idle`` without ``"idle"``);
- invalid drift settings (``emit_drift`` with ``clock`` and no
  ``drift_threshold`` under ``"page_hinkley"`` or ``"cusum"``, unknown
  ``drift_options`` keys, ``"ddm"``/``"eddm"`` without exactly one of
  ``error_above`` or ``error_above_sigma``);
- invalid column or list inputs (formula target with ``group`` and no ``clock``,
  duplicate columns or column used as both target and feature, ``min_weight``
  length mismatch or ``inf``, ``emit_selected``/``emit_averaged`` with one slot
  per target, ``emit_feature_health`` on featureless models, levels outside
  ``(0, 1)``, empty sets or grids, duplicate ``ridge`` values, or reserved spec
  names ``""``, ``"spec"``, ``"group"``).

Setting a dependent parameter while its parent switch is off is refused rather
than silently ignored:

- drift options (``drift_delta``, ``drift_threshold``, ``drift_kind``,
  ``drift_options``, ``drift_action="reset"``) without ``emit_drift``;
- ``average_eta`` without ``emit_averaged``, or ``selection_half_life`` without
  ``emit_selected`` or ``emit_averaged``;
- ``error_inflation_form`` on models other than ``ewridge``, ``rls``,
  ``kalman``, ``ar``, ``vector_ar``, and ``hawkes``;
- ``resid_autocorr_lag`` without ``emit_autocorr``, or any diagnostic's
  ``*_half_life``, lag count (``robust_se_lags``, ``ljung_box_lags``,
  ``arch_lm_lags``), or ``white_interaction_terms`` without its switch;
- ``long_half_life`` without ``session_shrink``, ``session_gap`` without
  ``session``, ``gap_cap`` or ``restart_after_step_back`` without ``clock``,
  ``conformal_rate`` without ``conformal``;
- horizon parameters without a reading diagnostic, ``horizon_span`` without
  ``clock`` or beside ``horizon_rows``, ``robust_se_span`` without
  ``emit_robust_se`` or beside ``robust_se_lags``, ``hac_kernel`` without a
  horizon;
- ``snapshot_every``, ``max_rows_between_snapshots``, ``window_budget``, or
  ``closed="both"`` without ``window_size``;
- model-specific mismatched options (``sgd`` loss-only options or ``power``
  outside ``"inv_scaling"``, ``ftrl`` ``strict_binary`` on ``"squared"``,
  ``holt`` ``trend_half_life`` with ``trend=False``, ``kmeans`` ``dead_frac``
  with ``split_merge=0``, ``scale_floor`` with ``standardize=False``, ``bocpd``
  ``robust_beta`` with ``covariance_type="full"``, ``hmm`` transition priors
  with ``tvtp_coef`` or seeding options with explicit ``means``/``covs``,
  ``rcov`` kernel/preavg cross-options, ``kalman`` ``coef_half_life`` beside
  ``q``, or ``coef_every``/``max_rows_between_coefs`` on models without
  coefficients).

Specs returned by builders are always valid. Mutated or hand-written spec dicts
are re-validated with the same rules everywhere they enter
(:class:`rheon.polars.ModelBank`, :func:`output_fields`, :func:`output_index`,
:func:`coef_fields`, and the command line), refusing unknown keys.
"""

from rheon._spec import (
    amf_classifier,
    amf_regressor,
    amrules,
    ar,
    arf_classifier,
    arf_regressor,
    audit,
    bandit,
    bocpd,
    coef_fields,
    coef_index,
    corrchange,
    dcc,
    ddsketch,
    deco,
    dependence,
    dist_fit,
    dynamic_factor,
    ew_class,
    ew_cov,
    ewm_moments,
    ewridge,
    expectile,
    fm,
    ftrl,
    garch,
    glm,
    gmm,
    half_space_trees,
    hat_classifier,
    hat_regressor,
    hawkes,
    hmm,
    hoeffding_tree_classifier,
    hoeffding_tree_regressor,
    holt,
    huber,
    isotonic,
    kalman,
    kmeans,
    knn_classifier,
    knn_regressor,
    krls,
    lasso,
    marginal,
    micro,
    multinomial,
    online_bagging_classifier,
    online_bagging_regressor,
    online_boosting_classifier,
    ordinal,
    output_fields,
    output_index,
    pa,
    pca,
    power_variation,
    quantile,
    random_cut_forest,
    rcov,
    realized,
    rls,
    sarima,
    seqtest,
    sgd,
    sgt_classifier,
    sgt_regressor,
    spectral,
    tdigest,
    to_json,
    tobit,
    vector_ar,
)
from rheon._spec_ensemble import online_bagging, online_boosting

__all__ = [
    "ar",
    "audit",
    "ew_class",
    "ew_cov",
    "ewm_moments",
    "ewridge",
    "expectile",
    "ftrl",
    "garch",
    "dist_fit",
    "glm",
    "gmm",
    "hawkes",
    "hmm",
    "holt",
    "huber",
    "kalman",
    "kmeans",
    "lasso",
    "bocpd",
    "corrchange",
    "dcc",
    "deco",
    "dependence",
    "marginal",
    "rcov",
    "micro",
    "output_fields",
    "coef_fields",
    "coef_index",
    "output_index",
    "pa",
    "pca",
    "power_variation",
    "quantile",
    "realized",
    "rls",
    "seqtest",
    "sgd",
    "fm",
    "ordinal",
    "tdigest",
    "ddsketch",
    "spectral",
    "isotonic",
    "knn_classifier",
    "knn_regressor",
    "krls",
    "vector_ar",
    "hoeffding_tree_classifier",
    "hoeffding_tree_regressor",
    "amf_classifier",
    "amf_regressor",
    "hat_classifier",
    "sgt_classifier",
    "hat_regressor",
    "sgt_regressor",
    "amrules",
    "arf_classifier",
    "arf_regressor",
    "online_bagging_classifier",
    "online_bagging_regressor",
    "online_boosting_classifier",
    "online_bagging",
    "online_boosting",
    "bandit",
    "half_space_trees",
    "random_cut_forest",
    "sarima",
    "dynamic_factor",
    "multinomial",
    "tobit",
    "to_json",
]
