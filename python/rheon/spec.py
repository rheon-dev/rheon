"""Spec builders: ``rheon.spec.ewridge("m", targets=[...], ...)``.

A spec is what a model bank runs: one model, the columns it reads, and the
parameters every model shares -- the clock, the decay, the groups, the weights
and the warm-up. It is a plain dict, JSON-able, and the same thing as a
``[[specs]]`` entry in the CLI's TOML. A builder assembles one, checks it and
returns it. :class:`rheon.polars.ModelBank`, the ``rheon`` namespaces and
the ``rheon`` command line take lists of them.

The builders are the documented way to write a spec. A dict written by hand is
checked the same way when it is used. Only a builder can tell a misspelt
keyword from a missing one at the call.

.. rubric:: The stream parameters

Every builder takes these after its own parameters, with the meaning, units and
refusals below. `What every spec takes
<https://github.com/rheon-dev/rheon/blob/main/docs/MODELS.md#what-every-spec-takes>`_
shows them at work.

``targets``, ``features``
    Column names. A target is what the model predicts. A feature is what it
    reads from the same row. A model with no target (``ew_cov``, ``ewm_moments``,
    ``kmeans``, ``gmm``, ``micro``, ``pca``, ``deco``, ``bocpd``, ``corrchange``,
    ``hmm``, ``rcov``, ``half_space_trees`` and ``random_cut_forest``) takes
    ``features`` alone, ``bandit`` takes ``features``, ``reward`` and ``arm``,
    ``audit`` takes ``columns`` alone, and ``holt``, ``seqtest``, ``ar``,
    ``vector_ar``, ``garch``, ``hawkes``, ``dcc``, ``realized``,
    ``power_variation``, ``tdigest``, ``ddsketch``, ``spectral`` and
    ``dist_fit`` take no features: each reads its targets alone. A target
    computed from its own row's columns, such as a return against the mid,
    is a column: make it with Polars' ``with_columns`` before the bank. A log
    ratio ``(pl.col("price_5m") /
    pl.col("mid")).log()`` or a difference sits about zero, where ``hit_rate``
    takes its sign. A :func:`rheon.target` is a column under a name of
    its own. A target may also be a window expression looking ahead
    (:mod:`rheon.polars.ops`), named by its alias: ``(rp.ops.ewm_mean("mid",
    half_life="10s", window_size="1m", reverse=True) - pl.col("mid")).alias("fwd")``. The
    bank resolves it when the row's window closes, and learns the row then,
    under the ``embargo``. ``fit_predict`` asks the embargo to cover the
    longest forward ``window_size``. Under ``group`` it needs a ``clock``.
    :func:`rheon.polars.stream.with_windows` with ``like=`` the spec writes
    the same target as a column.
``fit_intercept``
    Whether the fit has a level of its own: a constant 1 is put in front of
    the features. Default ``True``. Without it nothing is centred, and a fit
    through the origin is least squares through the origin.
``clock``
    Why: rows are not evenly spaced, and forgetting should follow the stream's
    own time. What: a column that never runs backwards within a group; the row
    count when ``None``. A ``Datetime``, ``Date`` or ``Duration`` column is a
    temporal clock, and the parameters measured in clock units are then
    durations (*Clock units*, below). A numeric column is a clock in its own
    units, and need not be a time. Sort by a feature and clock on it:
    ``half_life`` becomes a bandwidth in that feature's units, and the fit a
    local regression in it.
``half_life``, ``lam``
    Why: a stream drifts, so older rows should count less. What: the decay.
    ``half_life`` is the clock distance over which a row's weight halves;
    ``lam`` is the factor per clock unit, ``0.5 ** (1 / half_life)``. ``inf``
    forgets nothing. A list of half-lives fits one instance per value, side by
    side. Units: clock units.
``gap_cap``
    Why: a gap in the stream, a weekend or a feed that stopped, would otherwise
    forget everything at once. What: a ceiling on the clock step between two
    rows a model learns from, finite and above ``0``, and required with
    ``clock``. The ceiling also caps the step a run of skipped rows hands the
    row after them, however long the run. A step the ceiling cut is a break.
    Across a break a fit keeps what it learned and ages by ``gap_cap``, since
    a fit describes a relation that outlasts a halt. Lags and window
    operators, which describe the last few rows, start over.
    ``ew_cov`` and ``marginal`` clear their lagged co-moments there, and
    ``rcov`` and ``corrchange`` their rings, because a lag counts rows, and the
    row before such a gap is not one row back from the row after it. A break
    releases nothing an ``embargo`` holds (its entry, below). For no forgetting
    at all, set ``half_life = "inf"``. Units: clock units.
``restart_after_step_back``
    What a clock that runs backwards within a group means. Why: a step back
    can be a new start, such as a replayed day or a restarted feed. Or it can
    be a late row: a transposed pair, a row a minute late, two sources never
    merged. Only the caller knows which size is which. What: unset (the
    default), every step back is refused under ``on_step_back="error"`` (or
    skipped as a stale row under ``on_step_back="skip"``). Given, a step back
    no larger than it is a late row, refused under ``on_step_back="error"``
    or skipped under ``on_step_back="skip"``. A larger one resets the model;
    ``0`` resets at every step back. Needs ``clock``. It guards learning:
    ``predict`` scores a row before the last learned clock against the state
    as it stands, either way. Units: clock units.
``on_step_back``
    What to do when a group's clock steps back on a late row: ``"error"``
    (the default) or ``"skip"``. Under ``"error"``, any step back (when
    ``restart_after_step_back`` is unset) or any step back no larger than
    ``restart_after_step_back`` refuses the chunk before learning any of it.
    Under ``"skip"``, those stale rows are skipped for that group without
    affecting other groups: the output row is all-null, the group's clock and
    model state stay untouched, the row does not enter an ``embargo`` or
    ``label_clock`` buffer, ``clock_backwards`` in :meth:`ModelBank.summary`
    counts it, and one :class:`~rheon.ReadinessWarning` summarizes the chunk
    when any rows were skipped. With ``restart_after_step_back`` set, a step
    back strictly larger than it still resets that group's model. Setting
    ``"skip"`` needs ``clock``.
``session``, ``session_gap``
    Why: a stream in market-data-like sessions has boundaries where the clock
    stops measuring time -- overnight, over a weekend. What: ``session`` names
    a column whose value changes at such a boundary. ``session_gap`` is the
    clock step to apply there, finite and at least 0, and capped at
    ``gap_cap`` like any other step; ``"reset"`` starts the model over
    instead. Units: clock units.
``weight``
    A row-weight column. A row of weight 0 is scored and teaches nothing, and
    it leaves the clock where it was: the next row decays as if it were not
    there. A null weight skips the row. ``seqtest`` and ``audit``
    refuse a weight column, and ``rcov`` takes only weights of 0 and 1, since
    each counts rows: a chunk with another weight is refused, naming the row.
``min_weight``
    Why: a model should report only once it has seen enough data to have
    converged, so it never reports a number it is not yet informed enough to
    give. What: the weight a model must have seen before its outputs stop being
    null; the model learns from every row either way. A list gives one
    threshold per target. These models keep a weight per target: ``ewridge``,
    ``lasso``, ``kalman``, ``huber``, ``quantile``, ``expectile``, ``glm``,
    ``holt``, ``ar``, ``sgd``, ``pa``, ``ftrl``, ``rls``, ``garch``,
    ``realized``, ``power_variation``, ``tdigest``, ``ddsketch``,
    ``spectral``, ``isotonic``, ``hoeffding_tree_regressor`` and
    ``amf_regressor``; ``ew_class``, ``hoeffding_tree_classifier`` and
    ``amf_classifier`` keep the weight of their labeled rows; and
    ``marginal``'s table has its ``corr``, ``beta`` and ``t_stat`` gated per
    target. Each checks a target's threshold against that target's own
    weight: the rows it was present on, at their raw weights,
    decayed, and inside the window under one. ``rls`` learns only from rows on
    which every target is present, so its targets' weights are equal. The other
    models check the shared ``weight_sum``. The ``weight_sum`` field is the
    shared weight in every model. So a target that is often null is gated on
    its own rows, and its first prediction comes later than the others'. Units:
    ``weight_sum`` units, not rows. ``rcov`` reports nothing per row, and its
    ``min_weight`` withholds a closed block's ``rcov`` and ``rcorr``: each row
    weighs 0 or 1 there, so the floor is a count of the block's returns, and
    a block with fewer is reported as one too short to estimate from. A
    finite number: a floor at ``inf`` would withhold every row for good while
    the model learned from each. The default depends on the model:

    .. list-table::
       :header-rows: 1
       :widths: 45 55

       * - the default
         - models
       * - one per unknown: the features, and the intercept when there is
           one
         - ``lasso``, ``kalman``, ``huber``, ``quantile``, ``expectile``,
           ``rls``, ``sgd``, ``pa``, ``ftrl``, ``glm``
       * - the feature count plus one (1 for ``holt``)
         - ``ew_cov``, ``ew_class``, ``kmeans``, ``micro``, ``holt``
       * - 3
         - ``marginal``, ``deco``
       * - 1
         - ``bocpd``
       * - 0, each having a gate of its own or nothing to gate
         - ``ewridge``, ``seqtest``, ``rcov``, ``hmm``, ``corrchange``,
           ``audit``, ``hawkes``, ``garch``, ``dcc``, ``realized``, ``pca``,
           ``power_variation``, ``tdigest``, ``ddsketch``, ``ewm_moments``,
           ``ar``, ``spectral``, ``sarima``, ``gmm``, ``isotonic``, ``krls``, ``vector_ar``,
           ``dependence``,
           ``hoeffding_tree_classifier``, ``hoeffding_tree_regressor``,
           ``amf_classifier``, ``amf_regressor``,
           ``bandit``, ``dist_fit``, ``half_space_trees``, ``random_cut_forest``
``emit_target_weight``
    Why: a row whose target is null teaches that target nothing but still
    adds to the shared ``weight_sum``, so a row can show ``weight_sum`` above
    ``min_weight`` and ``withheld_reason = "below_min_weight"`` together.
    What: write ``weight_sum_<target>`` beside ``weight_sum``, per instance: the
    weight that target's ``min_weight`` read on the row, with
    ``weight_sum``'s meaning (before the row, and inside the window under
    one). It is the target's own weight where the model keeps one, and
    ``weight_sum`` in ``seqtest``, ``hawkes`` and ``dcc``, which keep none.
    Default ``False``. Refused for a model with no target, and for
    ``marginal``, which writes no prediction to withhold. To keep a row out
    of the learning without dropping it, give it weight 0 in the ``weight``
    column: it is still scored.
``min_settled_frac``
    Why: a history shorter than the half-life may not represent the process,
    such as regimes or seasons the half-life was chosen to average across.
    What: predictions are withheld while ``settled_frac``, how far the decay
    window has filled toward its steady state (``1 - 2 ** (-T /
    half_life)``, ``T`` the decay time seen), is below it. A fraction in
    ``[0, 1)``: ``0.5`` waits one half-life, ``0.75`` two. Default ``0``,
    off, since a fit kept as weighted means is unbiased from its first row
    when the process is stationary. Needs a decay: a finite ``half_life``, or
    ``lam`` below 1. ``marginal`` predicts nothing, so it withholds its
    table's ``corr``, ``beta``, ``t_stat``, ``t_stat_serial`` and split
    instead, as ``min_weight`` does, at the fraction the next row would read.
``max_error_inflation``
    ``ewridge``, ``rls``, ``kalman``, ``lasso``, ``glm``, ``ar``,
    ``vector_ar`` and ``hawkes``. Why: a fit from too
    little data adds its estimation error to every prediction's. What:
    predictions are withheld while ``sqrt(1 + estimation variance / noise)``
    is at or above it, the factor by which estimation error is expected to
    inflate the prediction error over the noise floor. Per model:

    .. code-block:: text

        ewridge   sqrt(1 + edf / (n_kish - edf - 1))   default sqrt(2)
                  sqrt(1 + max(edf / (n_kish - edf - 1), h(x)))
                                                  under window_size
        rls       sqrt(1 + k_total / n_kish)      off unless set
        lasso     sqrt(1 + df / n_kish)           off unless set, per path point
        kalman    sqrt(1 + z' P⁻ z / R)           off unless set, per row
        glm       sqrt(1 + W(η̂(x)) ρ x̃'(G+P)⁻¹x̃)  off unless set, per row

    ``ewridge``'s, and ``ar``'s, ``vector_ar``'s and ``hawkes``' (each a
    least-squares fit read the same way), is the error of a row the fit has
    not seen: at equal weights and Gaussian features the variance of that
    row's error over the noise is ``1 + p / (n - p - 1)`` exactly (the mean
    of an inverse Wishart matrix), and at a given Kish size equal weights
    are the worst case, so the form bounds every weight profile. It is
    infinite where ``n_kish <= edf + 1``: at ``p + 1`` rows of equal weight
    the fit passes through every row it has seen, and the next row's error
    has no finite variance. ``edf / n_kish``, the mean leverage of the rows
    already fitted, read 0.33 where an unseen row's is 0.53 (ten
    coefficients, 30 rows) and 0.83 where it is 13.5 (12 rows).
    ``error_inflation_form="in_sample"`` reads that form instead.
    ``edf`` is the effective degrees of freedom the last solve used, at most
    ``k_total`` (``rls``'s fading prior makes its bound conservative);
    ``df`` the active coefficients plus the intercept (Zou, Hastie and
    Tibshirani 2007); ``n_kish`` Kish's effective sample size. ``kalman``'s
    is exact and per row: ``P⁻`` the coefficients' covariance carried
    through the row's clock gap, ``R`` the noise, ``obs_var`` or the
    residual variance, so a row far from the design reads larger. ``glm``'s
    is per row on its working response: ``W(η̂(x))`` the row's Fisher weight,
    ``ρ`` the Kish decay variance share, and ``(G + P)⁻¹`` the inverse
    penalized Fisher information (the family's dispersion cancels).
    ``ewridge`` under ``window_size`` reads the row's own leverage ``h(x)``
    beside the average, so a row off the span its rows leave open (a
    collinearity it breaks, a flat feature it moves) is withheld however many
    rows came before it (:func:`ewridge`, *Which rows are served*). A ratio
    above 1; ``inf`` switches it off. It reads Kish's count, so uneven
    weights withhold for longer, and adding a feature moves the gate with
    the model.
``error_inflation_form``
    ``ewridge``, ``ar``, ``vector_ar`` and ``hawkes``: which statistic the
    noise gate reads, and how the first solve and the residual spread start.
    ``"bound"`` (the default) is the form above. Its first solve waits for
    Kish's size to reach a row per coefficient, whatever the weights' scale
    (a sum of weights compared with a count of unknowns made a row's weight
    a count: weights of ``1e-3`` never solved, weights of 100 solved on the
    first row); a given ``min_weight`` is still a weight. Its ``sigma``
    folds each residual over the row's deflator ``eps = sqrt(1 + p / (n_kish
    - p - 1))``, read before the row, and reports ``eps * sqrt(S)``, ``S``
    the fold: a young fit's residuals carry its estimation error, so a raw
    fold reads the noise high until they wash out, and the deflator, steady
    once the fit is, cancels there. ``"in_sample"`` reads ``sqrt(1 + edf /
    n_kish)``, the first solve at a weight of a row per coefficient, and the
    raw fold: a state saved before ``"bound"`` existed goes on that way.
    Under ``prior_weight`` the gate reads ``sqrt(1 + edf / n_kish)`` and
    ``sigma`` folds raw under either: the fit is read given its prior, whose
    rows ``p / (n - p - 1)`` does not count.
``emit_error_inflation``
    ``ewridge``, ``rls``, ``kalman`` and ``glm``: write
    ``error_inflation_<slot>``, the same factor for the row's own features
    (*What a spec writes*, below). Default ``False``. Not ``lasso``, which
    keeps no factor to read a row's leverage from.
``coef_every``, ``max_rows_between_coefs``
    How often the ``coef`` field is filled, as ``solve_every`` and
    ``max_rows_between_solves`` schedule a solve. ``coef_every`` writes a
    ``coef`` row once the clock has moved that far since the group's last
    one, or since the group's first row before the first. It is a number of
    the clock's units, a duration on a temporal clock (``"5m"``), or ``0``
    for every row. ``max_rows_between_coefs`` writes one after that many
    rows the group's stream learns: a row whose features and weight are
    usable, a row with a null target included. A row of weight 0 counts in
    no clock, so it is no row of this count either. With
    both, whichever comes first. The clock is the one the models are stepped
    on, so a gap capped at ``gap_cap`` counts as the cap. Without a clock
    column it is the row's number, the first row being 1: ``coef_every=10``
    writes the tenth row, the twentieth and so on. A reset of the clock
    starts the count over. Under either, the ``coef`` rows are the same
    however the stream is chunked. ``predict`` reads neither: it fills
    ``coef`` on each chunk's last accepted row of each group. With neither, the default, ``coef`` is
    filled on **each group's** last row within every chunk: one row per
    group per chunk, not one per chunk. Only that schedule follows the
    chunking; every other field is chunk-invariant, so one chunk or a
    thousand gives the same numbers. Refused on a model that reports no
    coefficients. Units: clock units, and accepted rows.
``embargo``
    Why: a target that is a forward quantity over ``h`` clock units is not
    known at the row it sits on. Learning it there hands the model ``h`` of
    the future before it predicts the rows in between. What: each row is
    scored where it sits and held back from learning until the clock has
    moved this much further on. The residual, ``sigma``, the metrics, drift,
    the conformal band, ``weight_sum`` and ``min_weight`` all see it then.
    The delay counts the time that passed on the clock column, skipped rows
    included, not the capped step the models decay by. Where a session
    change restarts the clock it counts ``session_gap``. A row exactly the
    delay later releases a row, and the time is held exactly: in integer
    nanoseconds on a temporal clock, and by one subtraction of the two rows'
    values on a number clock, in integers on an integer clock. A break
    releases nothing early: its events
    wait with the row after it, and run when that row is learned. A reset
    drops the held rows. A row of weight 0 is held for nothing and releases
    nothing: it is scored as ``predict`` scores it, from the rows learned
    before it, so it does not see a label that matured at its own clock,
    and a later row at an earlier clock is never scored by a model that
    learned a label still held there. The held rows are part of the
    group's state, which ``max_state_bytes`` bounds in all: without
    ``max_held_rows`` they split what is left with the model's instances,
    half each beside one model. ``max_held_rows`` bounds them by count and
    gives them a part of the cap of their own, that many rows at the most
    bytes a held row takes, said at the call; the model keeps the rest.
    Give it where the rows held over the embargo need more than their
    share, or a model more than half. A chunk that would hold more is
    refused, the bank as it was. ``held_overflow="drop_oldest"`` is refused
    beside an embargo: every row waits the same delay, so the row that
    arrived first is the next to be learned. Units: clock units, or without
    a ``clock`` the group's rows, a skipped row included.
``label_clock``, ``max_held_rows``, ``held_overflow``
    Why: when each label arrives at a time of its own, a flight's delay at
    its landing, one delay for every row learns some labels before they are
    known and others late. What: a column of each row's label time, on the
    clock's own type. Each row is scored where it sits, from the labels
    known by then, and held until the first row whose clock reaches its
    label time, exactly at the time included. Then its label is scored
    against the prediction, interval and spread the row was served with,
    and the row is learned then, so a short delay can be learned before an
    earlier long one. A learned row is dated by its own arrival, not its
    label time: one newer than every row learned moves the model's clock to
    its arrival, and one older than the newest learned is learned with no
    step at its weight times ``0.5 ** (age / half_life)``, its age being how
    much older it arrived, on the capped clock. So only the differences in
    delay discount, and a delay every row shares does not shrink the weight
    the model reports and gates on. A row scored reads its distance from
    the newest row learned. A window (``window_size``) keeps its rows by
    their label times. ``resid`` on the row is its label less that served
    prediction. ``embargo=d`` is the case
    ``label_clock = clock + d``, and gives the same numbers wherever the
    clock adds up exactly. A row with weight 0 is held for nothing and
    releases nothing, as under ``embargo``: it is scored as ``predict``
    scores it, from the labels learned before it, not from those its own
    clock has reached, and it takes no room under ``max_held_rows``. A row
    whose label time is null is scored and not held: its label never
    arrives, and :meth:`~rheon.polars.ModelBank.summary` counts it in
    ``labels_missing``. A null label time is how to keep a row that is only
    to be scored out of the held rows. A label time before its row's clock
    is refused, naming the row. A list gives one column per target; this
    version takes a list only when every entry names the same column.
    ``max_held_rows`` bounds the rows a group holds; past it
    ``held_overflow="refuse"`` (the default) refuses the chunk and
    ``"drop_oldest"`` drops the row that arrived first, counted in
    ``labels_dropped``, as a clock reset's drop is. Rows still held at the
    end are not learned unless the state is saved and resumed. Refused
    beside ``embargo``, a window-expression target, ``group_close``, a
    ``session`` column and ``drift_action="reset"``; for ``holt``,
    ``kalman``, ``hmm``, ``micro``, ``hawkes`` and a clock ``bocpd``, whose
    score reaches from the newest learned row; and for ``ar``,
    ``vector_ar``, ``sarima``, ``garch`` and ``dcc``, whose prediction reads
    the newest values learned as its lags. Cost: a held row is placed in label-time order by
    bisection, moving the shorter side of the buffer, 0.006 microseconds a
    row with about 100 rows held and 0.38 with about 800 (Apple M4 Pro).
``group``, ``group_close``
    One model state per value of the ``group`` column. ``group_close`` says
    when a key is finished, so its state can be dropped. ``"monotone"``: the
    key column never decreases, so a key below the largest one fed is done.
    ``"session"``: a key's span ends where its ``session`` value changes. A
    finished group's accumulators are emitted through
    :meth:`rheon.polars.ModelBank.closed_groups`, which is what keeps a bank
    over an unbounded key space bounded. Without it every key ever seen stays
    in memory.
the diagnostics
    ``emit_sigma``, ``emit_zscore``, ``emit_se_coef``, ``emit_selected``,
    ``emit_averaged`` with ``average_eta`` (both with
    ``selection_half_life``), ``emit_metrics`` with
    ``metric_quantiles``, ``conformal`` with ``conformal_rate`` (default ``"auto"``,
    or a number such as 0.05) and ``conformal_symmetric``, ``emit_conformal_p`` with
    ``conformal_p_window_rows`` or ``conformal_p_window_size``,
    ``resid_quantiles``,
    ``emit_autocorr`` with ``resid_autocorr_lag``, ``emit_drift`` with
    ``drift_delta``, ``drift_threshold``, ``drift_action``, ``drift_kind``
    and ``drift_options``,
    ``emit_calibration`` and ``emit_spiegelhalter`` with
    ``calibration_half_life``, ``emit_breaks`` with ``breaks_half_life``,
    ``emit_robust_se`` with ``robust_se_half_life``, ``robust_se_lags`` and
    ``robust_se_types``, ``emit_specification``, ``emit_arch_lm`` with
    ``arch_lm_lags``, and ``emit_white`` with ``white_interaction_terms`` (all
    sharing ``specification_half_life`` and ``ljung_box_lags``),
    ``horizon_rows`` or ``horizon_span`` beside any of those four, with
    ``hac_kernel``, ``robust_se_span`` beside ``emit_robust_se``, ``emit_tails`` with
    ``tails_half_life``, ``emit_influence``, ``emit_cooks_distance`` and
    ``emit_dfbetas`` with
    ``influence_half_life``, ``emit_feature_health`` with
    ``feature_health_half_life``, ``feature_ks_window_rows`` with
    ``feature_ks_recent_rows`` (or ``feature_ks_window_size`` with
    ``feature_ks_recent_span``), and ``emit_clocks``. Each adds fields to the
    output, listed below. A model with no residual refuses them by name, all
    but ``emit_clocks``. A ``*_half_life`` beside a switch is that diagnostic's
    own memory, in clock units: when left out, four times the fit's memory for
    the calibration and the fit's memory for the others; ``inf`` is the
    run-once form, which forgets nothing. The fit's memory is the instance's
    half-life, with two exceptions. Under ``window_size`` it is the half-life
    whose exponential weights have the window's Kish size ``n``,
    ``ln 2 / ln((n + 1) / (n - 1))`` rows. With nothing decaying inside the
    window ``n`` is ``window_size``, and the half-life is about
    ``window_size / 2.885`` rows, or ``window_size * ln 2 / 2`` clock units on
    a clock column. Beside a decay ``n`` is the Kish size of the decayed
    weights inside the window, taken in its continuous form on a clock column.
    The windowed CUSUM's null share reads the window itself instead, since a
    window absorbs a level as a mean over its rows (``emit_breaks`` below).
    For ``kalman`` the fit's memory is its ``coef_half_life``, the shortest
    finite one where a list gives one per coefficient; the windowed CUSUM's
    null share reads the list's intercept entry instead, the memory at which
    a level is absorbed, and a pinned intercept leaves the plain sum. A
    diagnostic folds a row
    only once the instance is ready: the row's prediction past every gate, the
    stream 95% settled on the longest finite memory the model keeps where it
    forgets, and a standardizing ``sgd`` or ``pa`` past its scaler's warm-up.
    That memory is the fit's, but ``holt``'s trend (``trend_half_life``, four
    times its level's by default), the longest of ``kalman``'s
    ``coef_half_life`` and ``half_life``, ``ewridge``'s ``long_half_life``,
    ``lasso``'s ``select_half_life`` and the Huber scale's
    ``huber_scale_half_life`` of ``huber`` and ``sgd``. The twin fits of ``break_wald`` and
    feature health read no prediction, and fold every row. ``horizon_rows`` is
    the target's horizon in rows: the rows a target that looks ahead shares its
    shocks over, so that its residuals overlap. Without a clock column it
    defaults to ``embargo``, rounded up. With one the horizon is a span of the
    clock, ``horizon_span``, which defaults to ``embargo``: each reader weighs
    two rows ``dt`` apart in time, whatever the rows between them, on the
    clock as it ran: a gap ``gap_cap`` shortens, or a session change, cuts
    the memory but not the pairs, since a target that looks ahead overlaps
    whatever the model forgets there, and only a reset empties a reader. The
    CUSUMs, ``break_wald`` and RESET sum the weights exactly over a ring of
    the rows inside ``B = 2 * horizon_span``, held to ``max_state_bytes``;
    ``se_coef_hac`` and Breusch and Pagan's over the scores summed in 64
    buckets of ``B / 64``, each pair's weight off by under 1/64.
    ``robust_se_span`` gives ``se_coef_hac``'s ``B`` outright.
    ``hac_kernel`` is the window those weights take under a declared horizon:
    ``"truncated"`` (the default) weighs a pair 1 inside the horizon and 0
    past it, ``"bartlett"`` by the triangle ``max(0, 1 - |dt| / B)``, and
    ``"trapezoid"`` 1 inside the horizon, falling to 0 at ``B``. Residuals of
    a target ``h`` ahead share shocks for ``h`` rows and no further, so the
    truncated window reads their long-run variance without the triangle's
    shrinkage, which lets a 5% test reject 6% to 8% of quiet rows under an
    overlap; it is not positive semi-definite in every sample, so Bartlett's
    at ``B`` stays the floor: each coefficient's ``se_coef_hac`` is the
    larger of the two, a Wald test reads Bartlett's variance where the
    window's is not positive definite, and the CUSUMs read Bartlett's ratio
    inverted onto the window. A bandwidth written outright,
    ``robust_se_lags`` or ``robust_se_span``, stays Bartlett's; any other
    name is refused, and so is ``hac_kernel`` where no horizon is read.
    ARCH LM, White's
    test and Spiegelhalter's read their residuals as independent in the order
    scored, and are refused under a horizon on the clock; ``ljung_box`` is
    null there, with one notice. ``horizon_rows`` on a clocked spec reads the
    horizon in rows instead, and ``horizon_span=0`` reads none. Under it the
    calibration's, Breusch and Pagan's and RESET's tests take their long-run
    variance in ``hac_kernel``'s window, Bartlett's at twice it in lags as the
    floor, the CUSUMs and ``break_wald`` their terms' long-run factor, and
    Ljung and Box skip the lags inside it. ``se_coef_hac``'s lags
    default to twice the horizon too: an ``embargo`` of 2.5 is a horizon of 3
    rows, and 6 lags. A horizon read from ``embargo`` gives at most 64 lags,
    and a :class:`rheon.ReadinessWarning` says so past it.
    `docs/DIAGNOSTICS.md
    <https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md>`_
    orders them by the question each answers, with their thresholds,
    false-alarm rates, costs and the theory behind them, and a recipe for each.
``max_state_bytes``
    A ceiling in bytes on bounded per-group state kept by a model or
    diagnostic that accepts one (such as ``robust_se_types`` and bounded-state
    models like ``hawkes``, ``corrchange`` and ``audit``). When a model or
    diagnostic exceeds half its budget, a :class:`rheon.ReadinessWarning`
    notes the footprint; past the budget, the spec is refused. Refused on
    models and specs without a bounded state cap. It has no fixed ceiling:
    the bank holds it to its ``max_total_bytes``, since one group cannot
    hold more than every group together. A cap above the total, 1 GiB where
    none is set, is refused when the bank is built, naming the total that
    would hold it; to give a group more, raise ``max_total_bytes`` with it,
    or pass ``float("inf")`` there for no bound.

``standardize``, which eleven models take, defaults to ``False`` in ``ewridge``,
``huber`` and ``quantile``, and to ``True`` in ``kalman``, ``sgd``, ``pa``,
``ftrl``, ``kmeans``, ``micro``, ``expectile`` and ``glm``. Each builder says what it scales;
``glm`` also takes ``None``, its first release's penalty.

.. rubric:: Clock units

A parameter measured in clock units is written one of two ways, and the
clock column decides which:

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

A duration is a polars expression that reads no column, such as
``pl.duration(minutes=10)``, or a ``datetime.timedelta``. It may also be
polars' duration text, such as ``"10m"`` or ``"1h30m"``: whole numbers of
``ns``, ``us``, ``ms``, ``s``, ``m``, ``h``, ``d`` or ``w``, added up in any
order, as polars reads them (``"30m1h"`` is ``"1h30m"``). A month, a quarter
and a year have no fixed length, so ``"1mo"``, ``"1q"`` and ``"1y"`` are
refused. The spec keeps a duration as text, the form the command line's TOML
takes. A ``half_life`` grid names its instances by it (``@h10m``). ``0`` and
``inf`` mean the same in every unit, so they may stay numbers beside durations;
the word ``"inf"`` (or ``"infinity"``, in any case) is kept as the number.

The clock parameters are ``half_life``, ``gap_cap``, ``restart_after_step_back``,
``session_gap``, ``coef_every`` and ``embargo`` above, ``drift_threshold``,
``conformal_p_window_size``, ``feature_ks_window_size``, ``feature_ks_recent_span``,
``horizon_span``, ``robust_se_span`` and each diagnostic's own ``*_half_life``
below, and in the models ``window_size``,
``snapshot_every``, ``solve_every``, ``ew_cov``'s ``pca_every``, ``micro``'s
``prune_every`` and the model half-lives: ``long_half_life``,
``select_half_life``, ``coef_half_life``,
``revert_half_life``, ``trend_half_life``, ``holt``'s
``seasonal_half_life``, ``damping_half_life`` and ``period``, and
``huber_scale_half_life``,
``hawkes``' ``kernel_half_lives``, a list of them, ``garch``'s
``warm_span``, ``dcc``'s ``warm_span`` and ``margin_warm_span``,
``spectral``'s ``periods`` and ``spacing``, ``glm``'s and
``expectile``'s ``refit_span``, and
``kmeans``' ``warm_span``, ``update_every`` and ``split_merge_every``,
``realized``'s and ``power_variation``'s ``window_size``,
``ewm_moments``' ``lag_tolerance`` and a lag written on a term's leg
(``"x@5m"``),
``hmm``'s and ``bocpd``'s ``warm_span``, ``bocpd``'s ``hazard``,
``corrchange``'s ``permute_every`` and ``monitor_span``, ``audit``'s
``distinct_window_size``, ``huber``'s and ``sgd``'s
``huber_refit_span``, ``quantile``'s ``quantile_refit_span``,
``dependence``'s ``bin_warm_span`` and ``rank_every``, ``marginal``'s
``bin_warm_span`` and ``bin_refit_span``, ``kalman``'s and ``hmm``'s
``smooth_span``, and
``holt``'s and ``kalman``'s ``forecast_spans``, a list of spans. Each that
counts rows where the quantity has a meaning on the clock has its count
beside it, such as ``warm_rows`` beside ``warm_span``, ``bocpd``'s
``hazard_rows`` beside ``hazard`` and ``smooth_lag`` beside ``smooth_span``,
and the two are refused together.

Each mixture is refused, naming the column, the parameter and the fix: a
temporal clock with a clock parameter given as a plain number, a numeric clock
with a duration, and one spec that gives both. A rate per clock unit has no
duration form, so a temporal clock refuses one too: ``lam``, ``kalman``'s
``q`` and ``hawkes``' ``kernel_decays``. Give the half-life the rate stands
for as a duration instead.

A temporal clock is read in its own integer nanoseconds, and a duration in
seconds, so the column's own unit never reaches the fit. The same instants as
``Datetime("ms")``, ``Datetime("us")`` or ``Datetime("ns")`` give the same
numbers. A model reads only the gap between consecutive rows. The bank takes
that gap in integer nanoseconds before it becomes seconds, so a nanosecond
timestamp keeps its nanoseconds whatever the stream's age. The previous row's
instant is part of the state, so a loaded bank goes on exactly. A clock must
lie between the years 1677 and 2262, the range nanoseconds in a 64-bit integer
cover. A ``Date`` or a coarse ``Datetime`` past that is refused, naming the
row. A time zone changes nothing, because a ``Datetime`` is stored in UTC, so a
change of clocks for summer time neither stretches nor folds the clock. Where a
clock quantity reaches an output, it is in seconds: ``holt``'s trend is per
second. :meth:`rheon.polars.ModelBank.summary`,
:meth:`rheon.polars.ModelBank.groups` and
:meth:`rheon.polars.ModelBank.closed_groups` give clock values in the clock
column's own type, as ``emit_clocks``' fields do. A ``Time`` column is
refused, because a time of day starts again at midnight.

.. rubric:: What a spec writes

A bank adds one struct column per spec, named after the spec. Every field but
``coef``, ``support_coef`` and the standard errors (``se_coef``,
``se_coef_hc0`` and ``se_coef_hac``) is computed from the state *before* the
row updates it, so a prediction is out-of-sample and a diagnostic never sees
the row it describes. Those fields report the fit *after* the row: ``coef`` on
row *t* is the fit row *t + 1* is predicted with. Under an ``embargo`` the
row's own update waits for the delay, so ``coef`` on row *t* is the fit after
the rows *t* released, and row *t + 1* is predicted with it only when *t + 1*
releases none. A regression writes, with ``<t>`` a target:

``pred_<t>``
    The prediction. Null until ``min_weight`` is reached, and on a row the
    model skipped (a null feature or weight).
``resid_<t>``
    ``y - pred``; null where the target is null.
``weight_sum``
    The accumulated weight before this row's update and before its own decay.
    ``0`` on a stream's first row. One behind the row count while nothing is
    forgotten. ``1 / (1 - lam**d)`` once forgetting balances arrival, for
    unit rows ``d`` clock units apart (``lam = 0.5 ** (1 / half_life)``). A
    weight, not a count of rows: at a half-life of 600 with rows 0.1 apart it
    settles near 8,657, and Kish's ``n_kish`` is the sample size.
``coef``
    The coefficients of the fit after the row's update, the ones the next row
    is predicted with (under an ``embargo``, as above). They are one flat
    list: per (target, grid combination) slot in the order the ``pred``
    fields declare them, the intercept and then one entry per feature. Null
    on rows where it is not filled (``coef_every``), which are most rows, and
    a list stores nothing for a null row. :func:`coef_index` maps each
    position to its term, and ``.list.get(position)`` reads it. For an
    ``(n, k)`` matrix, ``k`` being :func:`coef_index`'s height, keep the rows
    that carry it and fix the width: ``.list.to_array(k)``, then
    ``to_numpy()``. :func:`coef_fields` names the column each becomes when
    the struct is unnested.
``settled_frac``
    How far the decay window had filled toward steady state before this row:
    ``1 - 2 ** (-T / half_life)`` with ``T`` the decay time the models have
    seen, so ``0.5`` at one half-life, ``0.75`` at two, whatever the row rate.
    Null where nothing decays. What ``min_settled_frac`` gates on.
``withheld_reason``
    Why the row's predictions are withheld, as a ``Categorical``, and null
    where nothing was: one dtype whatever reasons a release names, so the
    outputs of two releases stack, join and compare. The bank's own gates,
    ``below_min_settled_frac``, ``below_min_weight`` and
    ``above_max_error_inflation``, are named in that order, the first that
    withheld anything; where none did, the model's own reason for its null:
    ``below_warm_rows``, ``ill_conditioned``, ``unstable_rate``,
    ``not_identified``, ``scale_ratio_moved``, ``not_separated``,
    ``level_beyond_sample``, ``feature_negative``, ``target_not_positive``,
    ``not_converged``, ``above_max_state_bytes``, ``outside_link_range``,
    ``on_bound`` or ``level_collapsed``. One more of the bank's own is
    named before every other, ``inherited_label_window``: a ``label_clock``
    spec with a ``window_size``, in a bank loaded from a file an earlier
    version saved, whose window still holds rows that version kept by their
    label time. Every field that reads the window is null until they have
    left it, and from then on the window holds what a fresh run's does.
    ``sigma``, and what reads it (``zscore``, ``se_coef``, the conformal
    interval's bounds, ``conformal_p``), stay null, with the reason named,
    for up to a window more, until the errors of the predictions served from
    such a window have left the residual spread's window too; the
    prediction stands on those rows.
    ``below_warm_rows`` is the model's own warm-up: the rows ``kmeans``,
    ``hmm`` and ``bocpd`` hold to seed their centres, states or prior from
    (``warm_rows``), a count of rows, where ``min_weight`` is a weight, the
    rows ``kalman`` takes a target's prior from before it is sized, the
    rows ``garch`` buffers for a target's start, and the rows before
    ``deco``'s standardizer holds more than five effective rows, while it
    has no level, and the rows a ``holt`` heuristic start holds.
    ``target_not_positive`` alone names a row whose prediction stands: a
    multiplicative ``holt`` season's row whose target, or the level or
    seasonal factor its update would make, is 0 or below, which is
    predicted and not learned. Only that form's ``Enum`` holds
    ``target_not_positive``; every other spec's holds the reasons before it.
    ``ill_conditioned`` is an ``ewridge`` fit withheld because its normal
    equations are past the condition at which a solve keeps a digit: its
    ``coef`` and ``support_coef`` are null too, and the solve is counted in
    ``solve_failures``. The estimate and the limit are in the ``ewridge``
    builder's docstring. A ``krls`` prediction is withheld for the same
    limit, read on its kernel system (the ``krls`` builder's docstring).
    It is also a ``gmm`` whose covariance with ``reg_covar`` no longer
    factorizes, so that no row can be scored: the model starts over from
    that row. ``unstable_rate`` is an ``sgd`` target whose learning rate is
    past its stability bound, in a state saved before each ``sgd`` step's
    rate was capped so that it cannot overshoot its own row
    (the ``sgd`` builder's docstring): that state keeps the check it was
    saved with. ``not_identified`` is a ``garch``
    start whose rows do not yet tell its variance process from a constant
    variance, or a ``dcc`` start whose rows do not tell its correlation's
    recursion from constant correlation, so it buffers more rows before it
    reports, or a ``vector_ar`` fit whose regressors' moments are not yet
    positive definite; each builder's docstring has the test. It is also an
    ``isotonic`` row whose feature lies outside the range of the rows learned
    before it, or comes before any, where the fit is not identified and
    ``out_of_bounds`` is ``"nan"``, or a ``krls`` row before the first
    learned row or under an empty clock window. It is also a ``hawkes`` fit its events do
    not identify: a node with no excitation over the observation, or two
    terms the events cannot tell apart. ``scale_ratio_moved`` is a
    ``corrchange`` span whose correlation statistic passed its critical
    value while the two columns' scale ratio moved inside it, where the
    statistic is off its null law: its ``flag`` is null; the
    ``corrchange`` builder's docstring has the check. ``level_beyond_sample`` is a
    ``tdigest`` or ``ddsketch`` level its rows do not identify yet: past the
    expected level of the smallest or largest row, ``1/(n + 1)`` and
    ``n/(n + 1)`` for ``n`` rows; the ``tdigest`` builder's docstring has
    the rule. ``feature_negative`` is a ``garch`` row
    under ``vol="garch"`` or ``"gjr"`` with an input (a feature) below 0,
    which its variance equation cannot read: the row reports nothing and is
    learned as a row of weight 0. ``not_converged`` is a ``gmm`` start whose
    fit still moves between tries of its buffer, or a ``garch`` start (a
    ``dcc`` margin's included) whose fit is not at its optimum by its Newton
    decrement, so it buffers more rows; ``above_max_state_bytes`` is a
    ``gmm`` buffer at its ``max_state_bytes`` with no start, which is never
    forced. No other model names either, so no other spec's ``Enum`` holds
    them. A ``gmm`` start also waits as ``not_identified`` and
    ``not_separated``, and the ``gmm`` builder's docstring has each
    condition. Fields null for another reason,
    such as a skipped row or a statistic not yet due, leave it null. An
    ``Enum`` rather than a string, because a string column costs sixteen
    bytes a row even when every value is null.
``support_coef``
    Each coefficient's data share, how much of it the data determined rather
    than the ridge: on ``coef``'s rows, of the same fit after the row, for
    ``ewridge``, ``huber`` and ``quantile``. It is ``1 - ridge * (S^-1)_jj`` in
    ``[0, 1]``, with ``S`` the system the solve inverts (for the robust models,
    the Gram as the loss weighs the rows), laid out like ``coef``. A duplicated
    pair reads ``0.5`` each, a clean design ``1``, a column the standardiser
    dropped ``0``; the intercept is not a share and is null. Not ``lasso``,
    whose L1 penalty has no such matrix.

A model that is not a regression writes fields of its own, which its builder
describes. Per model, the fields of the plainest spec are listed in
`docs/OUTPUTS.md
<https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md>`_, and
:func:`output_fields` lists them for the exact spec you built.

A grid writes one set of fields per instance or slot, suffixed. A grid is a
list of half-lives, a list of ``ridge`` values, two or more ``feature_sets``,
or ``penalties``. A half-life grid is one instance per entry, and suffixes
every field (``@h…``). The other grids are slots within an instance, and suffix
the fields of each slot, ``pred``, ``resid`` and the per-slot diagnostics, by
its combination. ``lasso`` also writes the path point it has selected, once per
instance. ``emit_selected`` and ``emit_averaged`` choose across every slot of a
target, so their fields take no suffix:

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

**Every name follows one grammar, which is stable.** Read left to right, a
name is the kind (``pred``, ``abs_resid``, ``lag_corr``), then its qualifier,
then the target or the columns it is about, then the grid point after ``__``
and the instance after ``@``. A qualifier is a number glued to the letter that
says what it is: ``q`` a quantile level, ``l`` a lag (``abs_resid_q0.05_y``,
``mahal_q0.99``, ``lag_corr_l1_x0_x1``). The grid point uses letters too:
``r`` a ridge and ``p`` a lasso penalty, and the instance ``h``, a half-life.
A thing the spec has several of is numbered where it is named, glued to its
word: a principal component ``pc0`` (``pc0_var``, ``pc0_loading_x0``), an
``hmm`` state ``state0`` (``filtered_state0``), a ``kmeans`` centre
``cluster0`` (``coef_cluster0_x1``).

``<slot>`` below is a target with its suffix. :func:`output_index` gives every
field with the values its name encodes, so a field is reached without building
its name. Avoid ``__`` and ``@`` in target names and feature-set labels if you
parse the names downstream.

The diagnostics add, per slot:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - switch
     - fields
     - what they hold
   * - ``emit_sigma``
     - ``sigma_<slot>``
     - The EW standard deviation of the slot's out-of-sample residuals.
       Its weight ages on every row the model sees, a row with no
       prediction included, so it forgets across a gap as the clock says.
       A row of weight 0 counts in no clock, so it ages nothing. Under a
       ``window_size`` it is the window's, as the fit is, and so is
       everything below that reads it. The residuals
       of the predictions a readiness gate withholds are among them: a
       gate withholds output only, so ``sigma`` -- and ``zscore``, the
       drift detector's scale, the ranking of ``emit_selected`` and
       ``emit_averaged`` and the conformal interval ``m * sigma`` -- is the same
       whatever ``min_weight``, ``min_settled_frac`` or
       ``max_error_inflation`` says, and can be a number on a row whose
       prediction is withheld. On ``ewridge``, ``ar``, ``vector_ar`` and
       ``hawkes`` under ``error_inflation_form="bound"`` (the default) it
       is ``eps * sqrt(S)``: ``S`` the EW mean of each residual squared over
       its row's ``eps^2 = 1 + p / (n_kish - p - 1)``, ``p`` the slot's
       coefficients and ``n_kish`` Kish's size before the row, a residual
       with ``eps`` infinite left out, and ``eps`` the row's own. A young
       fit's residual carries its estimation error, ``eps`` times the
       noise's on average, so the raw mean read high in the warm-up; where
       ``eps`` is steady the deflator cancels and ``sigma`` is the raw
       mean's. Before the first solve, at Kish's size of a row per
       coefficient, there is no fit and so no residual. Under
       ``"in_sample"`` it is the raw mean, and reads none below a weight of
       a row per unknown unless ``min_weight`` sets the floor lower. Under
       ``embargo`` each row's is the residual of the prediction it was
       scored with.
   * - ``emit_zscore``
     - ``zscore_<slot>``
     - ``resid / sigma``: how surprising the row was, in units of the
       model's own recent error.
   * - ``emit_error_inflation``
     - ``error_inflation_<slot>``
     - ``sqrt(1 + h(x))`` for *this* row, ``h(x)`` the estimation variance
       of its prediction over the noise. It says how much estimation error
       is expected to inflate this prediction's error over the noise floor.
       Large for a row leaning on a direction the data never showed.
       ``ewridge``: ``x' S^-1 x / n_kish``, the row's leverage against the
       factor the fit came from; ``rls``: ``z' A^-1 z * s2 / s1``, the same
       in the sum form it keeps; ``kalman``: ``z' P⁻ z / R``, exact. One
       triangular solve or quadratic form a row, which is why it is opt-in.
       ``ewridge``'s and ``rls``'s gates read the stream average, which is
       free; ``kalman``'s reads this value.
   * - ``emit_se_coef``
     - ``se_coef``
     - On ``coef``'s rows and laid out like it, each coefficient's standard
       error, in ``coef``'s own units (the intercept's included). ``ewridge``:
       ``s * sqrt(diag(T M T'))``, ``M = S^-1 / n_kish`` the
       coefficients' covariance over the noise and ``T`` the map ``coef`` is
       read out by; it leaves out the ridge's sandwich, so it errs large.
       ``rls``: ``sigma * sqrt(s2 / s1 * diag(A^-1))``, the same in sum form.
       ``kalman``: ``sqrt(diag(T P T'))``, its posterior, exact. Under
       ``error_inflation_form="bound"`` (the default on ``ewridge`` and
       ``ar``), ``s = sqrt(S)`` is the deflated residual noise scale without
       the next-row predictive leverage factor ``eps`` that ``sigma`` and
       ``zscore`` carry, so ``se_coef`` is not inflated during warm-up; under
       ``"in_sample"`` (and on ``rls``) ``s`` is the row's ``sigma``. Null
       until there is one. A report, not a gate.
       Refused for ``lasso`` (post-selection), ``huber`` and ``quantile``
       (an M-estimator's covariance is a sandwich), ``holt`` (no covariance
       of its coefficients) and the gradient models (no second moment).
   * - ``emit_robust_se``
     - ``se_coef_hc0``, ``se_coef_hc2``, ``se_coef_hac``, ``se_coef_cluster``
     - Beside ``se_coef``, on ``coef``'s rows and laid out like it, the
       standard errors of the least-squares sandwich ``B^-1 M B^-1`` at
       ``robust_se_half_life``: ``B`` the EW Gram of ``(1, x)``, and ``M``
       White's ``sum(w**2 * e**2 * z z')`` for ``se_coef_hc0``, as 2.0.0
       wrote it (the out-of-sample residual ``e`` is the in-sample one over
       ``1 - h``, so these are HC3's numbers in MacKinnon and White's
       taxonomy), with Newey and West's lag products to ``robust_se_lags``
       at Bartlett's weights ``1 - l / (L + 1)`` for ``se_coef_hac``,
       written when there is a lag; under a declared horizon with the lags
       left out, in ``hac_kernel``'s window, each coefficient's error the
       larger of the window's and Bartlett's at twice the horizon. ``B``
       carries the fit's penalty ``P`` beside the rows, ``(B + P)^-1 M (B +
       P)^-1``, the matrix the fit inverts, at the sandwich's own weight
       ``W``: ``ewridge``'s ridge times ``W`` on the slopes, about their
       means, and 0 on the intercept, times each feature's variance under
       ``standardize``, as given on every coefficient under ``ridge_scale =
       "sum"``, and its ``prior_weight`` beside it; ``rls``'s ``delta`` times
       every decay since its first row; ``huber`` the same beside its own
       ``B``, and ``quantile`` it over its band's width ``2h``, the units of
       its check loss. Where the rows leave a direction unidentified,
       the penalty still bounds it, so the error reads a number where the
       unpenalized sandwich read none. ``robust_se_types`` lists the members
       to write, from ``"hc0"`` (the default), ``"hc2"`` and ``"cluster"``: ``se_coef_hc2``
       divides each residual by the row's own ``error_inflation``,
       ``sum(w**2 * (e / inflation)**2 * z z')``, which is unbiased for the
       row's noise variance under the fit as it is -- its decay, ridge,
       window and solve cadence -- where ``hc0`` errs large: at a half-life
       of 20 rows ``hc0`` read 1.10 of the coefficients' true variance and
       ``hc2`` 1.006. The in-sample forms HC0 to HC2 divide by the leverage
       of the every-row unpenalized fit, which holds only where a row's
       weight is the inverse of its noise variance; under decay they read
       0.77 to 0.92 of it, so they are not offered, nor ``"hc3"``, which
       is ``se_coef_hc0``. ``huber`` writes its M-estimator's sandwich in
       ``se_coef_hc0``: ``M`` from the score ``psi(e) = clamp(e, ±c)`` and
       ``B`` from ``psi'(e) = 1{|e| <= c}``, ``c`` the Huber cut the row was
       scored at (``"hc2"`` is refused there: it keeps no inflation).
       ``quantile`` writes its own sandwich there, statsmodels' ``QuantReg``
       ``vcov="robust"``: ``M`` from the score ``tau - 1{e <= 0}``, ``B``
       the Gram, the whole over ``f(0)**2``, the density of the errors at
       the quantile, an Epanechnikov kernel estimate at Hall and
       Sheather's bandwidth ``min(sd(y), IQR(e) / 1.34) * (Phi^-1(tau +
       h_n) - Phi^-1(tau - h_n))``. Online, each row's kernel term is
       taken at the bandwidth of the rows up to it, ``n`` their Kish
       count and the quartiles read from sketches of ``|e|`` either side
       of 0 at the levels ``tau`` puts them; null until a row has a
       bandwidth (``tau +- h_n`` inside ``(0, 1)``). ``"cluster"`` writes
       ``se_coef_cluster``, the cluster-robust sandwich with
       ``M = sum_g s_g s_g'``, ``s_g`` the sum of a cluster's scores
       ``w * e * z``: each session a cluster (it needs ``session``), so
       the clusters are runs of one value and a value that comes back
       after another starts a new cluster. It keeps the open cluster's
       sum and the closed ones' ``sum s s'``, ``(k + 1)**2 + k + 1``
       numbers whatever the number of sessions, and takes no small-sample
       factor: statsmodels' ``cov_type="cluster"`` with
       ``use_correction=False`` on sorted clusters.
       ``robust_se_types`` enforces
       ``max_state_bytes`` (256 KB per group by default, at most
       the bank's ``max_total_bytes``; warns past half, refuses past the cap).
       ``e`` is the row's out-of-sample residual, which carries its
       estimation error where the classical sandwich's in-sample residual
       does not, so it tends to read above statsmodels' ``cov_type="HC0"``
       and ``"HAC"``, though not always: run once on 1,500 rows over 50
       seeds the ratio ran 0.990-1.034 (HC0) and 0.985-1.059 (HAC), and on
       3,000 rows under a 5- to 20-row embargo 2-9% above. The lags default to twice
       ``horizon_rows``, or on a spec with no clock column to twice
       ``embargo`` once rounded up to whole rows (6 at 2.5), and to ``0``
       otherwise. Read from ``embargo`` they
       are at most 64, with a notice past it: each lag costs a slot
       ``(k + 1)**2`` numbers. On a target summing the next ``h`` rows'
       shocks against a persistent feature, the coefficient's true spread
       was 2.1-2.3 times ``se_coef`` at ``h = 5`` and 3.1-4.2 times at
       ``h = 20`` (``sqrt(h)`` is 2.2 and 4.5), and ``se_coef_hac`` read
       83-97% of it at ``L = h`` and 90-104% at ``2h``. ``ewridge`` and
       ``rls``, the least-squares fits, ``huber`` and ``quantile``.
   * - ``emit_clocks``
     - ``scored_clock``, ``learned_clock``, ``known_clock``
     - The row's own clock; the clock of the newest row the models had
       learned from, at a positive weight, when the row was scored; and
       when the row's target is known, its clock plus the ``embargo``, its
       ``label_clock`` value, or its own clock with no delay. Without a
       delay the newest learned row is the previous learned row; under
       ``embargo``, the newest row whose delay had passed. All three in the
       clock column's own type, a ``Datetime`` exact to the nanosecond;
       with no clock column, the row's index in its group, every row
       counted. ``known_clock`` is rounded up to the column's unit, and on
       a float clock it is one rounded addition, shown for reading: the
       bank decides a release by the difference of two clock values, never
       by this sum. Null on a skipped row; ``learned_clock`` null before
       the first learned row and after a reset; ``known_clock`` null for a
       null label time, for a formula target, whose window closes after
       the row is written, and from ``predict`` under ``label_clock``,
       which reads no label times. The three fields come last in the
       struct. ``scored_clock`` less ``learned_clock`` is at least the
       delay on every row, and a field formed from the row's target, such
       as ``resid``, may be used from ``known_clock`` on.
   * - ``emit_selected``
     - ``selected_<t>``, ``pred_<t>__selected``
     - The grid slot with the lowest score among the slots that predict
       on the row, an ``Enum`` of the slots' labels in grid order
       (``@h50``, ``r0.5``, ``a_r0.5``), and its prediction. Needs more
       than one slot per target, as ``emit_averaged`` does. A slot's score
       ``S`` is the EW mean of its raw squared out-of-sample errors, every
       slot's at one memory, ``selection_half_life``: ``S <- (lam W S + w
       e^2) / (lam W + w)``, ``W <- lam W + w``, read before the row, a row
       with no error ageing ``W`` alone. Two slots' errors on a row share
       its noise, which cancels from their difference when both are
       averaged over the same rows at the same weights; at each slot's own
       half-life it does not, and a short half-life's score is noisier
       than the differences being ranked. The default memory is the
       geometric mean of the grid's finite half-lives (infinite where
       there are none), the centre of the grid on the log scale, where its
       worst mismatch to any member, in ratio, is least; on a ridge or
       feature-set grid it is the model's half-life. Raw errors: a slot
       pays for its own estimation error. ``selection_half_life="own"``
       ranks each slot on its ``sigma`` at its own half-life instead.
       ``lasso``'s ``select_half_life`` ranks its path on one half-life.
   * - ``emit_averaged``
     - ``pred_<t>__averaged``
     - Every predicting slot's prediction averaged with weights
       ``exp(-eta * (S / S_best - 1))``, ``S`` ``emit_selected``'s score,
       so ``average_eta`` means the same thing whatever the target's
       units. ``inf`` is ``emit_selected``'s argmin, a tie shared. Hedges
       where selection commits. Its default is half the score's weight in
       rows, ``eta = R / 2``, ``R <- lam R + 1`` over the rows the least
       counted slot has scored, read at the row: with forgetting, a slot's
       log-likelihood is ``-(R / 2 sigma^2)`` times its mean squared error,
       so ``R / 2`` is the posterior weight's own ``eta``, and it stays
       bounded, near ``h / (2 ln 2)`` at a memory of ``h`` rows, as a
       weighting by summed losses (river's ``EWARegressor``) does not.
       Under ``selection_half_life="own"`` the score is each slot's
       ``sigma2`` at its own half-life and ``eta`` defaults to 1. The field
       is null only when no slot predicts. Needs more than one slot per
       target: one slot leaves nothing to average.
   * - ``emit_metrics``
     - ``ic_<slot>``, ``r2_<slot>``, ``hit_rate_<slot>``
     - Exponentially weighted correlation of prediction with target,
       out-of-sample R² against the running mean, and the share of rows
       whose sign the prediction got right, a row whose target or
       prediction is exactly 0 left out, as ``rp.eval.metrics`` leaves it
       out. On a logistic ``sgd`` or
       ``ftrl`` fit: the point-biserial correlation, the Brier skill score
       and accuracy at a 0.5 threshold, under the same names. On a Poisson
       ``sgd`` fit ``hit_rate`` is null: a positive rate against a count
       has no sign to hit. A list of names picks any subset of ``"ic"``,
       ``"r2"``, ``"hit_rate"`` and the scores below, each an EW mean at the
       model's half-life of its row score ``s_t``, read before the row:
       ``"mae"`` (``mae_<slot>``, ``s_t = |y − pred|``), ``"pinball"``
       (``pinball_<slot>`` at a quantile fit's own level, or
       ``pinball_q<τ>_<slot>`` at each level of ``metric_quantiles``, ``s_t
       = max(τ (y − pred), (τ − 1)(y − pred))``), ``"log_loss"``
       (``log_loss_<slot>``, binary probability fits only, ``s_t = −y ln p −
       (1 − y) ln(1 − p)``), and with ``conformal`` ``"coverage"``,
       ``"width"`` (``width_<slot>``, ``hi − lo``) and ``"winkler"``
       (``winkler_<slot>``, Winkler's interval score, the width plus ``2 /
       α`` times the distance outside the interval). ``metric_quantiles``
       is a list of levels in ``(0, 1)``.
   * - ``conformal``
     - ``lo_<slot>``, ``hi_<slot>``, ``coverage_<slot>``
     - An interval ``pred ± m * sigma`` at the asked coverage, and the
       coverage it has delivered. ``m`` is a tracked quantile of
       ``|resid| / sigma``, ``sigma`` the spread the row reads: it grows by
       ``conformal_rate * coverage`` on a miss and shrinks by
       ``conformal_rate * (1 - coverage)`` on a hit, so between steps the
       interval moves with ``sigma``. It starts at the Gaussian one,
       ``Φ⁻¹(1 - (1 - coverage) / 2)`` (1.645 at 90%), on the first row
       with a residual. Each step is times the row's weight over the EW
       mean weight of every row with a residual the layer has seen, scored
       or not, ``w / w̄``, so the long-run coverage weighted by ``w / w̄`` is
       the number asked for whatever the residuals do, and the weights'
       scale does not reach it. With unequal weights the share of rows
       covered can sit on either side of it. Null until the first
       ``sigma`` exists. The step is taken once per scored row, so ``m``
       moves faster in clock time where rows are denser; the delivered
       coverage decays on the clock. Under ``embargo`` or ``label_clock``
       each row is scored against the interval it was shown, when its
       label arrives; with hundreds of rows waiting, misses arrive in
       bursts and a fixed step overshoots. ``conformal_rate="auto"``, the
       default, divides the step by the rows waiting: ``0.05 / (1 + 0.1 * g * n)``,
       ``n`` the rows still waiting at each label's arrival averaged over
       the half-life, and ``g`` the density of ``|Z|``, ``Z`` standard
       normal, at the asked quantile (0.21 at 90%); and it waits for its
       first interval until the labels it has read outnumber the rows
       waiting, since the first to arrive were predicted by a model that
       had learned almost nothing. It is 0.05 when nothing waits, and held
       90% at a quarter of a fixed 0.05's width on New York's 2013 flights
       with 338 rows waiting. A sorted list of coverages, such as ``[0.8,
       0.9, 0.95]``, tracks an independent interval per level and writes
       ``lo_c<lvl>_<slot>``, ``hi_c<lvl>_<slot>`` and
       ``coverage_c<lvl>_<slot>``; the offsets are sorted as they are read,
       so the lower bounds do not rise and the upper do not fall across
       levels, and each tracker steps against its own offsets: its
       guarantee is per level before the sort. ``conformal_symmetric =
       False`` keeps two signed trackers a level, ``m_lo`` on ``−resid /
       sigma`` and ``m_hi`` on ``resid / sigma``, each at the tail ``α /
       2`` with the steps above and no clamp at 0, so the interval ``[pred −
       m_lo sigma, pred + m_hi sigma]`` follows a skewed error; its
       guarantee is per tail. Where ``m_lo + m_hi`` falls below 0 the
       bounds cross, and the row writes them in order, the interval it is
       scored against.
   * - ``emit_conformal_p``
     - ``conformal_p_<slot>``
     - The conformal p-value of the row's ``a_t = |resid| / sigma`` against
       a ring of past scores, ``(Σ ω_i 1{a_i ≥ a_t} + w_t) / (Σ ω_i +
       w_t)``, ``ω_i`` each score's weight decayed to the row and ``w_t``
       the row's own (a weightless row's the ring's mean), read before the
       row joins it: free of the weights' scale, and ``(count + 1) / (n +
       1)`` at unit weights. The ring keeps ``conformal_p_window_rows``
       rows, or the rows within ``conformal_p_window_size`` of the clock;
       by default ``ceil(10 · half_life)`` rows on a row clock with a decay,
       ten half-lives of the clock on a clock column with one (the longest
       of a grid), and 1,000 rows with none, a default shrunk to fit
       ``max_state_bytes``. Null until the ring holds a score.
   * - ``resid_quantiles``
     - ``abs_resid_q<p>_<slot>``
     - The exponentially weighted quantile of ``|resid|`` at level ``p``,
       at the model's half-life, each residual at its row's weight as in
       ``sigma``: an interval that assumes no distribution. One decaying
       DDSketch per slot answers every level, within ``tanh(1/128)``
       (0.78%) of the exact weighted quantile, in buckets that span the
       residuals of the last few dozen half-lives. Null until the first
       residual.
   * - ``emit_autocorr``
     - ``autocorr_<slot>``
     - The EW correlation of each residual with the one
       ``resid_autocorr_lag`` scored residuals back (default 1, at most
       2^20), within a run of adjacent rows, each residual -- and the pair
       it closes -- at its row's weight, as in ``sigma``. A gap capped by
       ``gap_cap`` or a session change starts a new run, as it clears the
       models' lags; the weights decay on every row's clock. A residual
       stream should look like noise; a value away from zero says the
       model is missing something.
   * - ``emit_drift``
     - ``drift_<slot>``
     - True on the row the drift detector finds a break: by default
       (``drift_kind = "page_hinkley"``) a Page-Hinkley detector on
       ``|resid| / sigma``, and under ``drift_kind`` one of the detectors
       listed below. Under Page-Hinkley each standardized error is censored
       to ``min(|resid| / sigma, cap)`` (Huber's capped increment, ``cap`` in
       ``drift_options``, default 4.0; ``float("inf")`` leaves scores
       uncapped and matches river's ``PageHinkley`` when ``drift_threshold``
       is set explicitly — omitting ``drift_threshold`` beside
       ``cap = float("inf")`` removes the heavy-tail outlier protection of the
       default pair and derives a threshold calibrated only for Gaussian
       residuals, so pass an explicit ``drift_threshold`` when heavy-tailed
       residuals are expected) and compared with its EW mean at the model's
       half-life, less ``drift_delta`` (default 0.5, in units of ``sigma``).
       Lowering ``cap`` bounds any single outlier's leverage on the running
       excess at the cost of a slightly slower climb during extreme jumps;
       raising ``cap`` responds faster to huge spikes at the cost of more
       false alarms on heavy-tailed noise. The excess times each row's clock
       step is summed: a break when the sum climbs ``drift_threshold`` above
       its lowest point. Lowering ``drift_threshold`` catches breaks sooner
       at a higher false-alarm rate; raising it suppresses false alarms at
       longer detection delay. The threshold is in ``sigma`` times clock
       units, a clock parameter: a number of the clock column's units, or a
       duration on a temporal clock (``"8m"`` is one ``sigma`` of excess held
       for eight minutes). It is required with a clock column, as ``gap_cap``
       is; without one a row is one unit, and leaving ``drift_threshold``
       unset derives it from ``(drift_delta, cap)`` via the capped half-normal
       Wald exponent to match the default ``(cap = 4.0, drift_delta = 0.5,
       drift_threshold = 8.0)`` Gaussian false-alarm rate (giving ``8.0``
       exact at the defaults, and scaling up when ``drift_delta`` is lowered,
       e.g. about ``30.6`` at ``drift_delta = 0.1``).

       How often Page-Hinkley flags a stationary stream depends on ``cap``,
       ``drift_threshold`` and the residuals' tails: at the defaults
       (``cap = 4.0``, ``drift_delta = 0.5``, ``drift_threshold = 8.0``) on a
       row clock across half-lives 50 to 200, Gaussian residuals have an
       implied rate near ``4e-8`` per row (0 flags in 200,000 rows), and
       Student's t residuals with three degrees of freedom flag about 0.1 to
       1.2 times per 100,000 rows (about ``1e-5`` per row). Passing
       ``drift_options={"false_alarm_rate": r}`` (without a clock column and
       without ``drift_threshold``) derives ``drift_threshold`` for a
       per-row Gaussian target rate ``r`` in ``(0, 1)`` from the capped
       half-normal Wald exponent (at ``cap = 4.0`` and ``drift_delta = 0.5``,
       about 3.93 at ``1e-4``, 5.14 at ``1e-5``, 6.34 at ``1e-6``); lowering
       ``false_alarm_rate`` trades detection speed for fewer false alarms. On
       a clock false alarms also depend on the steps, as CUSUM's do (below),
       since the step scales a row's noise as well as its excess: with
       uncapped scores (``cap = inf``, ``drift_threshold = 20``) on i.i.d.
       ``|N(0, 1)|`` errors with no decay and a mean step of 1, 0 flags in
       600,000 rows at steps of 1 and at steps drawn from ``Exp(1)``, and 144
       at steps of 0.1 nine times in ten and 9.1 otherwise. Under
       ``drift_action = "reset"`` each restarts the model.
       The first row after a weekend on a clock in seconds is such a step
       unless ``gap_cap`` bounds it, so set ``gap_cap`` beside a temporal
       clock. Each
       residual is scored against the ``sigma`` before its row, which
       trails a moving scale further where rows are sparser.
       ``drift_action = "reset"`` also starts the model over there: from
       the next row the stream is the one a fresh bank fed those rows
       makes, every field. That row reads a clock step of 0, as a fresh
       stream's first row does, so nothing the rebuilt model holds -- a
       prior, a covariance, the settled clock -- decays by the step before
       it; after skipped rows it reads the step from the first of them, as
       a fresh stream that began there would. Under an ``embargo`` the
       detection fires as a held row is released. The rows held behind it
       are kept and taught to the rebuilt model as they are released, the
       first at that same fresh step, so the model's own fields -- ``pred``,
       ``coef``, ``weight_sum`` -- are a fresh bank's fed the rows after
       the one that fired. Their residuals are read against the
       predictions those rows were shown, made before the reset, so the
       residual diagnostics are not that fresh bank's. The detector reads the
       residuals of the predictions a readiness gate withholds too, as
       ``sigma`` does, and can flag a row whose prediction is withheld: a
       gate withholds output only, so no ``min_weight``,
       ``min_settled_frac`` or ``max_error_inflation`` hides a break, or
       moves the restart a reset makes there.

       ``drift_kind`` keeps another detector in its place; each starts
       again after a flag, and ``drift_action`` applies to each:

       - ``"cusum"``, Page's (1954) tabular two-sided CUSUM on the
         residual over ``sigma``, ``z``: ``C+ = max(0, C+ + d * (z_eff - k))``
         and ``C- = max(0, C- + d * (-z_eff - k))``, ``d`` the row's clock
         step, a break where either passes ``h``. ``k`` is ``drift_delta``
         (default 0.5) and ``h`` is ``drift_threshold``, a clock parameter
         as above. By default (``drift_options["autocorr_adjust"] = True``),
         each slot tracks the exponentially weighted lag-1 autocorrelation
         ``rho`` of its standardized residuals (decayed with the model's
         half-life, cleared across clock gaps and session boundaries, and
         clipped to ``[0, 0.99]`` so negative autocorrelation never loosens
         the test) and divides ``z`` by the exact AR(1) long-run standard
         deviation factor ``sqrt((1 + rho_pos) / (1 - rho_pos))`` to form
         ``z_eff``. Without this scaling, Siegmund's white-noise calibration
         inflates the false-alarm rate by roughly 17 times at ``rho = 0.3``
         (and nearly 100 times at ``rho = 0.6``); with it enabled, positively
         autocorrelated residuals stay at or below the target rate while
         white-noise residuals remain well-calibrated. Passing
         ``drift_options={"autocorr_adjust": False}`` sets ``z_eff = z`` and
         reproduces Page's unadjusted recursion to the bit. Without a clock
         column, leaving ``drift_threshold`` unset derives ``h`` from
         ``drift_options["false_alarm_rate"]`` (default ``1e-4`` per row on
         standard normal errors) by inverting Siegmund's two-sided
         average-run-length formula: at ``k = 0.5`` the default ``h`` is
         about 8.05 (average run length about 10,000 Gaussian rows, ~10 flags
         per 100,000 white Gaussian rows and ~100 per 100,000 Student's t(3)
         rows). Lowering ``false_alarm_rate`` raises ``h`` and trades
         detection speed for fewer false alarms. Setting ``drift_threshold``
         explicitly (cannot be combined with ``false_alarm_rate``) fixes
         ``h`` directly: at ``k = 0.5`` on a row clock with
         ``autocorr_adjust=False``, the average run on standard normal errors
         is about 168 rows at ``h = 4`` and 465 at ``h = 5`` (~215 flags per
         100,000 Gaussian rows, ~420 on t(3)). On a clock it depends on the
         steps, since ``d`` scales the noise as well as the drift: at
         ``h = 5`` and a mean step of 1 it is 469 rows at steps of 1, 79 at
         steps drawn from ``Exp(1)``, and 30 at steps of 0.1 nine times in
         ten and 9.1 otherwise. Where a steady false-alarm rate matters, use
         a regular clock or a row clock.
       - ``"adwin"``, Bifet and Gavaldà's (2007) adaptive window on
         ``|resid|``, flag for flag river's ``drift.ADWIN``: an exponential
         histogram of the last rows (``max_buckets`` buckets of each size,
         default 5), scanned every ``scan_every_rows`` rows (32, river's
         ``clock``) once it holds more
         than ``grace_period`` (10), and cut where some split into ``n0``
         older and ``n1`` newer rows, each at least
         ``min_window_length`` (5), has means further apart than
         ``sqrt(2 * (1/m) * (V/n) * c) + (2/3) * c * (1/m)``, with
         ``V/n`` the window's variance, ``c = ln(2 * ln(n) / delta)``
         (``delta`` default 0.002; ``drift_options["false_alarm_rate"]``
         sets ``delta`` directly and cannot be combined with ``delta``) and
         ``1/m = 1/(n0 - L + 1) + 1/(n1 - L + 1)``, ``L`` the
         ``min_window_length``. A break where it cuts. At the defaults
         (``delta = 0.002``, ``range = "window"``), stationary streams flag
         near 0 per 100,000 rows on both Gaussian and Student's t(3)
         residuals; lowering ``delta`` (or ``false_alarm_rate``) requires a
         larger shift before cutting and lengthens detection delay.
         ``max_width``
         (default 1,000,000) bounds the window, river's has no bound.
         The second term's ``(2/3) * c * (1/m)`` is the paper's
         ``(2/3) * R * c * (1/m)``. ``range`` sets ``R``: by default
         ``"window"``, the range the window holds now, under which the
         flags are the same in any unit (each bucket keeps its least and
         greatest value), or a number, the residuals' range in the
         target's units. ``range = 1`` is river's, flag for flag, which
         takes ``|resid|`` to be of order 1: the same stream in another
         unit is cut sooner or later, or not at all (a threefold rise in
         the residuals' spread is found in 15 rows at a spread of 1 and
         not in 8,000 at 0.001), and ``|t3|`` errors flagged 15 times in
         200,000 stationary rows where the window's range flagged none. A
         bank applies one spec to targets and groups in different units,
         where one ``R`` cannot be right for all. The paper's false-alarm
         bound holds for a range known before the data; for ``|resid|``,
         which is unbounded, ``R = 1`` does not give it either.
         ``grace_period`` and ``min_window_length`` are river's, kept for
         its flags: the cut reads the window's plug-in variance, which is no
         bound on a few rows, and the two counts stand in for the term that
         would make it one (the empirical Bernstein bound's
         ``7 R ln(2/delta) / (3 (n - 1))``). At ``range = 1`` they decide
         nothing, since the bound is above 1 below about 60 rows; under the
         window's range they keep the first sub-windows from cutting.
       - ``"ddm"`` and ``"eddm"`` count errors: a row is one where
         ``|resid|`` passes ``error_above``, in the target's units (0.5
         for a probability of a 0/1 target makes an error a
         misclassification), or where ``|resid| / sigma`` passes
         ``error_above_sigma``, the same in any unit and so one number for
         every target and group of a bank (a row with no ``sigma`` is
         unread). They require one of the two. Neither has a per-row
         false-alarm rate parameter (``false_alarm_rate`` is refused; tune
         ``drift_sigmas`` or ``beta`` instead). DDM (Gama et al. 2004)
         flags past ``warm_start`` rows (default 30) where ``p + s``
         passes ``p_min + drift_sigmas * s_min`` (default 3, and above 1;
         river's ``drift_threshold``), ``p`` the error rate,
         ``s = sqrt(p * (1 - p) / n)``, and ``(p_min, s_min)`` the pair
         where ``p + s`` was least among rows
         whose rate has a deviation (``s > 0``: an error and a non-error
         both seen). EDDM (Baena-García et al. 2006) keeps the mean ``p'``
         and sample deviation ``s'`` of the rows between errors, and past
         ``warm_start`` rows and errors (and two distances) moves its
         largest ``p' + 2 * s'`` or flags where ``p' + 2 * s'`` falls
         under ``beta`` (default 0.9) times it. Each is river's
         ``drift.binary`` detector but at the start: river's DDM records a
         minimum of ``(0, 0)`` after ``warm_start`` clean rows and flags
         the next error (26 flags in 100,000 stationary rows at an error
         rate of 0.0027, a tenth of the errors; 2 here), and river's EDDM
         moves its largest from the first distance past ``warm_start``
         rows, a value the noisiest early distances set (40 flags in
         100,000 stationary rows at a rate of 0.2; 5.5 here). A stream
         whose first errors fall inside the warm start flags as river's
         does. river's warning levels are not kept.
       - ``"kswin"``, Raab et al.'s (2020) windowed Kolmogorov-Smirnov
         test on ``|resid|``: a ring of the last ``window_rows`` rows
         (river's ``window_size``), each row drawing ``stat_size`` of the
         older ones and comparing them with the newest ``stat_size`` by the
         two-sample statistic ``D``; a break where its exact p-value is at
         most ``alpha`` (default ``1e-4``, matching the shared
         ``false_alarm_rate = 1e-4`` target; ``drift_options["false_alarm_rate"]``
         sets ``alpha`` directly and cannot be combined with ``alpha``) and
         ``D > 0.1``, river's rule. By the two-sample Kolmogorov-Smirnov
         theorem, a test of size ``r`` against ``r`` at level ``alpha``
         rejects near ``D ≈ sqrt(ln(2 / alpha) / r)``. When ``stat_size`` is
         left out, rheon derives ``stat_size = max(2, ceil(ln(2 / alpha) /
         min_effect_size**2))`` from ``drift_options["min_effect_size"]``
         (default ``0.32``, the KS distance on ``|N(0, 1)|`` of a doubled
         standard deviation; in ``(0, 1)``, cannot be combined with explicit
         ``stat_size``) and sets ``window_rows = 3 * stat_size`` when
         ``window_rows`` is also left out (giving ``stat_size = 97`` and
         ``window_rows = 291`` at the defaults, catching doubled-SD shifts
         reliably at the same ``1e-4`` false-alarm rate). If ``window_rows``
         is given without ``stat_size`` or ``min_effect_size``, ``stat_size``
         is capped at ``max(1, window_rows // 3)``. The draw is seeded
         (``seed``, default 0; SplitMix64 taken by Floyd's algorithm), so a
         stream draws the same samples however it is chunked, and river's own
         draw is not reproduced. Because the test compares ranks, its null
         rate is distribution-free: at the defaults it flags about 4 to 8
         times per 100,000 stationary rows on Gaussian, Student's t(3), and
         AR(1) residuals alike. Passing
         ``drift_options={"alpha": 0.005, "window_rows": 100, "stat_size": 30}``
         reproduces river's defaults (about 130 flags per 100,000 rows).
         Lowering ``alpha`` (or ``false_alarm_rate``) or ``min_effect_size``
         enlarges the derived window and trades memory and detection delay
         for sharper resolution or fewer false alarms.

       Detector settings go in ``drift_options``, including ``cap`` (for
       ``"page_hinkley"``), ``autocorr_adjust`` (for ``"cusum"``),
       ``min_effect_size`` (for ``"kswin"``), and ``false_alarm_rate`` (for
       ``"page_hinkley"``, ``"cusum"``, ``"adwin"`` and ``"kswin"``), and
       for non-clocked detectors river's names except three that the spec
       uses for another thing: river's ``clock`` is
       ``scan_every_rows``, KSWIN's ``window_size`` is ``window_rows`` and
       DDM's ``drift_threshold`` is ``drift_sigmas``, and river's spelling
       of each is refused naming the spec's. A key the
       kind does not read is refused, and so are ``drift_delta`` and
       ``drift_threshold`` beside a kind that does not read them. ADWIN,
       DDM, EDDM and KSWIN count rows, not clock: each statistic is defined
       on a number of observations (ADWIN's bound on its parts' rows, DDM's
       binomial deviation, KSWIN's exact null on two samples of
       ``stat_size``), so a span of the clock has no meaning for them; any
       weight above 0 is one row. After a flag ADWIN and KSWIN start again
       empty, as river does; ``restart = False`` keeps what the flag left,
       the papers' form, where ADWIN flags a change again as the old rows
       left in its window are found. ADWIN's window and KSWIN's ring are
       held at the call to ``max_state_bytes`` (default 256 KB a group,
       every slot together, at most the bank's ``max_total_bytes``): ADWIN's at
       its ``max_width``,
       ``104 * levels + 104`` bytes at ``max_buckets = 5``, under 2 KB at a
       million rows; KSWIN's ``8 * window_rows + 48``.
   * - ``emit_calibration``
     - ``calibration_slope_<slot>``, ``calibration_intercept_<slot>``,
       ``calibration_wald_<slot>``
     - Mincer and Zarnowitz's regression of the outcome on the
       out-of-sample prediction, ``y = a + b * pred``, exponentially
       weighted at ``calibration_half_life``, and Wald's statistic for
       ``a = 0, b = 1``:
       ``(n_kish - 2) * ((mean(y) - mean(pred))**2 + (b - 1)**2 * var(pred)) / s2``,
       ``s2`` the regression's residual mean square and ``n_kish`` Kish's
       size of its weights. The slope is the multiplier to put on a
       prediction. Run once (``inf``) with unit weights, ``wald / 2`` is
       the least-squares F statistic, ``F(2, n - 2)`` under Gaussian errors,
       and ``wald`` is ``chi2(2)`` as rows accrue: on calibrated fits it
       passed 5.99, its 5% value, in 5.0-7.0% of 400 streams. Beside a fit
       that forgets it is conservative, since the fit absorbs a
       miscalibration at its own pace, which is why its memory defaults to
       four times the model's half-life. On a fit whose slope was 0.7 it
       passed 5.99 on 5% of rows at the model's memory, on 42% at four
       times it and on 89% run once; on calibrated fits, on 0.3-0.6% of
       rows at the model's memory and 0-0.3% at four times. A run-once
       calibration keeps
       the first predictions for good, so give ``min_weight`` a few rows
       per coefficient: from ``k + 1`` rows they dominated it. Under a
       horizon it is Wald's test of ``a = 0, b = 1`` with Newey and West's
       variance at twice it in lags, from the residual under the null,
       ``y - pred``. The coverage test's long-run variance under a horizon
       is the null's lag 0 times the indicators' own long-run factor, ``(G
       + 2 Σ_l k_l P_l) / G``, ``G`` their own lag 0, ``P_l`` their lag
       products and ``k_l`` Bartlett's weights: at or above 0 for any terms
       and continuous in them, the level the null's. On a clock column with
       an ``embargo`` and no ``horizon_rows`` the lags are on the clock: the
       test keeps every residual within ``B = 2 * horizon_span`` (``2 *
       embargo`` by default) of the row in a ring, weighs each pair by ``1 -
       dt / B``, and refuses the
       run once the ring would pass ``max_state_bytes``. On a quantile fit
       (``quantile``, and ``sgd`` under ``loss="quantile"``) the fields are
       ``calibration_coverage_<slot>``, the EW share of rows whose outcome
       fell below the prediction, and
       ``calibration_wald_<slot>``, its binomial test against the level
       ``q`` at Kish's size, ``chi2(1)``; and ``cusum`` sums ``(1{y < pred}
       - q) / sqrt(q (1 - q))``. Read as a mean's, a stable fit at ``q =
       0.9`` flagged both on every row; as a quantile's, on 0-1.7% and
       0.4-6.7% of rows at their 5% values.
   * - ``emit_spiegelhalter``
     - ``spiegelhalter_<slot>``
     - Spiegelhalter's (1986) z-statistic testing calibration of binary
       probability predictions against a 0/1 target, sharing
       ``calibration_half_life``. Run once (``inf``) it matches MAPIE's
       ``spiegelhalter_statistic``. Refused on non-logistic models (accepted
       by ``ftrl``, ``sgd(loss="logistic")`` and ``glm(family="binomial")``).
   * - ``emit_breaks``
     - ``studentized_<slot>``, ``cusum_<slot>``, ``cusum_sq_<slot>``,
       ``break_wald_<slot>``
     - Where the relationship broke. ``studentized`` is the row's
       recursive residual, ``resid / error_inflation``, over the spread of
       those before it at ``breaks_half_life``, read as a standard normal
       through Student's t at that spread's Kish size ``nu``:
       ``z = Phi^-1(F_nu(v / s))``, from the first row with a spread (exact
       at equal weights and conservative by up to about 0.7 percentage points
       at 5% at ``breaks_half_life <= 5``); 1 stands in for the inflation on
       a model without one (all but ``ewridge``, ``rls`` and ``kalman``).
       ``cusum`` is the standardized EW sum of the studentized residuals
       before the row, about ``N(0, 1)`` with no break. ``cusum_sq`` maps
       their EW sum of squares ``Z2 / S1`` onto a standard normal through
       ``Phi^-1(G_{K'}(K' Z2 / S1))``, where ``G_{K'}`` is the chi-square
       distribution at Satterthwaite degrees of freedom ``K' = 2 S1**2 / (r
       (beta* - 1) S2)``, so both variance rises and variance falls share
       the standard normal scale from the first rows at any memory.
       ``beta* - 1`` is the shrunk variance of a squared residual instead of
       a Gaussian's 2: ``beta*`` is the scale-free kurtosis of ``z`` at four
       times the memory, ``b2 = m4 / m2**2`` over ``K`` rows of Kish's size,
       corrected to ``beta = b2 (K + 2) / K`` (mean exactly 3 for Gaussian
       residuals, variance ``V = 24 (K - 1) / ((K + 4) (K + 6))``) and
       shrunk toward 3 by ``d = min(1, V / (beta - 3)**2)``, ``beta* = 3 +
       (1 - d) (beta - 3)``. Past 3 on long streams it read 0.28% of rows on
       Gaussian noise and 0.65-1.75% on Student's t with 5 to 3 degrees of
       freedom, where over 2 it read 7.5-30%; while the four-times memory is
       young no estimate learns such a kurtosis, and past 1.96 it read 7.7%
       of the first 150 rows on t(5) against 5.0% on Gaussian noise. Run
       once (``inf``) ``cusum`` is Brown, Durbin and Evans' CUSUM, ``cusum *
       sqrt(r)`` the path over ``r`` rows, read against ``±0.948 * (sqrt(T)
       + 2 r / sqrt(T))`` over a run of ``T`` (5%); ``cusum_sq`` is not
       their CUSUM of squares but the chi-square-mapped sum above. With a
       memory they are moving sums, each over its windowed null: a
       least-squares fit (``ewridge``, ``rls``, ``lasso``, ``kalman``) with
       an intercept absorbs a level at its own memory ``h_fit``, so
       ``cusum``'s variance is ``h_fit / (h_fit + h)`` of a plain sum's at
       the memory ``h``, and ``cusum_sq``'s scale shares its memory, a half.
       Each uses that share as far as its sums have filled: a sum of a few
       rows holds little of what the fit's mean spread a level over, so its
       share ``r`` runs from 1 at the first row to the filled one, read off
       the sums' own weights (their ``sum(w)`` at the memory against the
       fourth moment's at four times it). Over the filled share from the
       first row they passed 1.96 on 6.5-34% (``cusum``) and 11-16%
       (``cusum_sq``) of the 150 rows after the diagnostics' readiness
       beside ``ewridge`` at memories of 50 to 800; as filled, on 6.1-6.7%,
       and 5% once filled. Their spreads read 1.03-1.06 and 0.96-1.09 on
       clean streams, where undivided they read 0.48-0.94. Under
       ``window_size`` the fit absorbs a level as a mean over the window,
       weighted by the decay inside it, and
       a sum of its residuals cancels less. With no decay, and ``u =
       window_size * ln 2 / h``, ``cusum``'s share is ``1 + 2 exp(-u) / u -
       2 (1 - exp(-u)) / u**2``, 0.703 at the default memory. Beside a decay
       it runs from that form to ``h_fit / (h_fit + h)`` as the window grows
       past the half-life. Over it, beside windows of 100 and 400 rows with
       no decay and at half-lives of 50 and 200, the spread read 1.00-1.02;
       read as an exponential of the window's Kish size, 1.08-1.20.
       ``quantile`` with an intercept absorbs its coverage the
       same way, and its indicators' ``cusum`` is divided by the same share:
       over it, at ``q = 0.5``, 1.03-1.05 at memories of 50 and 200 and 1.09
       at 800, and up to 1.25 at 800 at ``q = 0.9``.
       The other fits keep the plain sum, whose spread reads below 1 beside
       them, so ``|cusum| > 3`` is conservative there and finds less: on
       clean streams at a half-life of 200 and memories of 50, 200 and
       800, ``huber`` 0.95, 0.81, 0.62 (it found every intercept break of
       half a noise sd), ``holt`` 0.92, 0.74, 0.52 (80%, 58%, 5% of them),
       ``sgd`` 0.78, 0.55, 0.37 (88%, 50%, none), ``ftrl`` 0.77, 0.53, 0.39
       (93%, 92%, 48%) and ``pa`` 0.51, 0.48, 0.47 (none). A gradient fit
       absorbs a level at its learning rate, and its CUSUM sees little of
       the move. ``break_wald``, whose twin fits read the target and the
       features alone, found 93-100% of the same breaks beside every model
       with features (``holt``'s level alone: 20-100%), and
       ``calibration_wald`` found none beside ``sgd`` and ``ftrl``.
       ``break_wald``
       is the Wald distance between two least-squares fits of the target on
       the slot's features, one at the memory and one at four times it,
       over the exact variance of their difference, about ``chi2(k)`` with
       no break, and null where its memory is ``inf``, where both fits read
       the whole stream. Beside a kind that decays nothing (``sarima``),
       whose fit's memory is ``inf``, ``emit_breaks`` is refused unless
       ``breaks_half_life`` is given: a finite one, or ``inf`` for the
       CUSUMs run once over the whole stream with ``break_wald`` null.
       That variance is singular over fewer than ``2k`` rows, whatever
       their weights, so it waits for them.
       It is formed from the difference of the fits' inverse Grams,
       ``D = A_f - A_s``, as ``D H_ff D' + A_s E_2 A_s + C + C'`` with
       ``C = D (H_ff - H_fs) A_s`` and ``E_2 = H_ff + H_ss - H_fs - H_fs'``,
       where each ``H`` is the sum of ``z z'`` weighted by the squares of
       the fast weights (``H_ff``), of the slow ones (``H_ss``) and by their
       products (``H_fs``): the matrix
       ``A_f H_ff A_f + A_s H_ss A_s - A_f H_fs A_s - A_s H_fs' A_f`` with
       each term the size of the whole, where those four are 500 times it or
       more over the first rows past the wait and cancel to it, so that the
       digits they would cancel are not the distance's.
       Over the slow fit's Gram for both, a feature whose spread fell
       tenfold with nothing broken passed 21.1 on 85% of streams; over the
       exact variance, on none. On 200 streams of
       3,000 rows with a break at 1,500, run once, the CUSUM crossed on 3.5%
       with no break and on every
       stream whose intercept moved half a noise sd, 244 rows after it
       (statsmodels' own: 5.0% and 277). It does not see a slope that moves
       on a centred feature, whose residuals keep a zero mean: it crossed on
       2.5%. Beside a fit at a half-life of 200, ``break_wald``
       passed ``chi2(3)``'s 0.01% value, 21.1, on no stream with no break
       and on every slope break, 55 rows after it; ``|cusum| > 3`` found
       every intercept break in 66 rows on the median and ``|cusum_sq| > 3``
       every variance break in 20, each passing 3 on 0.3% of the rows of
       streams with no break. ``drift`` found 1.5% of the variance breaks
       there and none of the others. Under a horizon each of the CUSUMs
       scales its variance by its terms' long-run factor (dividing ``cusum``
       by ``sqrt(f)`` and dividing ``cusum_sq``'s ``K'`` by ``f``), and
       ``break_wald``'s noise variance is times the studentized residuals':
       ``f = (1 + 2 B / G) / phi``,
       Bartlett's weights on the lag products over twice the horizon in
       lags, ``B``, over the same terms' lag 0, ``G``, of the terms less
       their least squares on a level and the CUSUM's weights, kept at four times the
       breaks' memory and divided by its exact mean on independent terms,
       ``phi``. It cannot fall to 0, lies in ``(0, (L + 1) / phi]`` for ``L`` lags,
       and a level shift does not raise it. Under the default ``hac_kernel``
       that ratio is inverted onto the window truncated at the horizon: the
       overlap whose Bartlett ratio it is, solved in closed form, read at
       its own long-run factor.
       The CUSUMs are then read through Student's t, and ``break_wald``
       through ``F(k, nu)`` onto ``chi2(k)``'s scale, at the factor's Kish
       size ``nu = phi N**2 / (2 Q)``, so a young factor reads as little
       evidence. One factor scales every coefficient ``break_wald`` tests,
       the residuals', which is a slope's only where its feature's scores
       persist across the horizon as the residuals do: for a feature with
       little memory (a return, a surprise) the slope's true factor is
       nearer 1, and the test is conservative for it by up to the factor,
       so do not declare a horizon for a test of a slope break alone on
       such a feature. On quiet streams ``|cusum| > 1.96`` held 4.6-5.5% with no
       overlap and 4.5-5.0% under one (4.6-6.9% under Bartlett's
       window); on a five-row look-ahead target
       against persistent features the CUSUMs passed their 5% values on 8%
       of rows and ``break_wald`` on 2.5-6.2%, where the plain forms passed
       on 33-65%.
   * - ``emit_specification``
     - ``ljung_box_<slot>``, ``breusch_pagan_<slot>``, ``ramsey_reset_<slot>``
     - What the fit is missing, each at ``specification_half_life`` and
       Kish's size ``n``. ``ljung_box``: Box and Pierce's ``Q = n *
       sum(rho_l**2)`` over ``ljung_box_lags`` lags of the residuals
       (default 10), and run once Ljung and Box's, ``chi2(L)`` with nothing
       missing: a missing lag or a half-life too long. Ljung and Box's
       ``(n + 2) / (n - l)`` at Kish's ``n`` passed its 5% value on 15.8%
       of iid streams at a half-life of 10 rows, Box and Pierce's on 4.8%.
       For a target that looks ahead ``h`` rows (``horizon_rows``, or
       ``embargo`` on a spec with no clock column) it tests lags ``h`` to
       ``h + L - 1``; under a horizon on the clock it is null, since the
       lags inside a span change with how densely rows come. Against
       Bartlett's covariance for autocorrelations past the residuals'
       built-in ``MA(h - 1)``; the plain ``Q`` passed its 5% value on 61% of
       the rows of five-row look-ahead streams with nothing missing, this one
       on 6.0-6.7%. ``breusch_pagan``: ``n R2`` of ``resid**2`` on the
       slot's features (Koenker's form), ``chi2(k)``: a spread that moves
       with them. ``ramsey_reset``: Ramsey's test, the Lagrange multiplier for
       ``pred**2`` and ``pred**3`` beside ``pred`` in a regression of the
       residual, ``chi2(2)``: a curvature the fit is missing. Run once they
       are statsmodels' ``acorr_ljungbox``, ``het_breuschpagan`` and
       ``compare_lm_test`` on the out-of-sample residuals. On 200 streams of
       3,000 rows, each passed its 5% value on 2.0-7.0% of the rows of
       streams missing nothing, run once or windowed, and on 98-100% of
       those missing what it looks for: an AR(1) at 0.3, a spread linear in
       a feature, a square of one. Under a horizon ``breusch_pagan`` and
       ``ramsey_reset`` are Wald's tests of the same coefficients with Newey and
       West's variance at twice it in lags: beside a five-row look-ahead
       target and AR(1) features at 0.5-0.95 their ``n R2`` forms passed
       their 5% values on 10-39% of rows, the Wald forms on 3.1-5.2%.
   * - ``emit_arch_lm``
     - ``arch_lm_<slot>``
     - Engle's (1982) ARCH LM statistic: ``n R2`` of squared recursive
       residuals regressed on their ``arch_lm_lags`` lags (default 10),
       asymptotically ``chi2(L)`` under no volatility clustering, sharing
       ``specification_half_life``. Run once (``inf``) it matches statsmodels'
       ``het_arch``. Capped at 256 KB per group across all slots.
   * - ``emit_white``
     - ``white_<slot>``
     - White's (1980) general heteroskedasticity test: ``n R2`` of squared
       recursive residuals regressed on a constant, the features, their
       squares and their pairwise products (when
       ``white_interaction_terms=True``, the default), or on a constant and
       the squares alone (when ``white_interaction_terms=False``), sharing
       ``specification_half_life``. Run once (``inf``) it matches statsmodels'
       ``het_white``. Capped at 256 KB per group across all slots (up to 21
       features for one slot with interaction terms, or 253 without); refused
       on ``glm`` and models with no features.
   * - ``emit_tails``
     - ``skew_<slot>``, ``kurtosis_<slot>``, ``jarque_bera_<slot>``
     - The EW skewness and excess kurtosis of the recursive residuals,
       ``resid / error_inflation`` (``resid`` on a model without one), at
       ``tails_half_life``, and Jarque and Bera's statistic, ``n / 6 *
       (skew**2 + kurtosis**2 / 4)`` at Kish's size, ``chi2(2)`` for
       Gaussian residuals. Run once they are ``scipy.stats``' ``skew`` and
       ``kurtosis`` and statsmodels' ``jarque_bera``. On 200 streams it
       passed 5.99 on 4.7-5.0% of the rows of Gaussian residuals, run once
       or windowed, and on every row of Student's t with 5 degrees of
       freedom. Tail kurtosis governs how often an uncapped detector flags
       heavy-tailed noise: with ``cap = inf`` at a half-life of 200,
       ``drift_threshold = 20`` flagged no row where kurtosis read under 4
       (Gaussian, t with 10, 6 and 5 degrees of freedom), 0.4 rows in
       100,000 where it read 8.6 (t with 4) and none at 30, and 6.3 where it
       read 36 (t with 3), 2.1 at 30, 0.4 at 50 and none at 80; the default
       Huber cap ``cap = 4.0`` censors isolated spikes so ``drift_threshold
       = 8.0`` holds t(3) near 0.1 to 1.2 rows per 100,000.
   * - ``emit_influence``
     - ``influence_<slot>``
     - How far the row moves the fit, in the fit's own metric: an online
       DFFITS, ``(v / s) * sqrt(h)``, ``h = error_inflation**2 - 1`` the
       row's leverage against the fit before it, ``v`` its recursive
       residual and ``s`` the spread of those before it at
       ``influence_half_life``. Its square is the move ``dbeta' A dbeta``
       over ``s**2``, times ``1 + h``. Run once with no ridge it is
       statsmodels' ``OLSInfluence.dffits`` at the last row of the rows so
       far (to 7e-11); it is not the in-sample DFFITS of an earlier row,
       which reads the rows after it too. ``ewridge``, ``rls`` and
       ``kalman`` only, which read a row's leverage. On clean rows its
       scale is ``sqrt((k + 1) / weight_sum)``, ``k`` the features: the
       99.9th percentile of ``|influence|`` read 2.5 to 3.2 times it, at
       half-lives of 20 to 1,000 rows and 2 to 10 features, so a cutoff of
       0.5 suits only some fits. ``|influence| > 4 * sqrt((k + 1) /
       weight_sum)`` held 0.001-0.014% of the clean rows there, and every
       row planted at six spreads out and six off the line, one in 200. At
       a half-life of 200 with 2 features that cutoff is 0.41, and the
       clean rows' 99.9th percentile was 0.29.
   * - ``emit_cooks_distance``
     - ``cooks_distance_<slot>``
     - Online Cook's (1977) distance for the row against the fit before it,
       ``w * e**2 * h / ((1 + h) * p * s**2)``, ``e`` the out-of-sample
       residual, ``h`` the row's leverage and ``p`` the fit's free parameters
       (each equality constraint fixes one), sharing ``influence_half_life``
       and adding 16 bytes a slot to the state. A row of weight 0 is scored
       as a unit-weight candidate.
       Run once with no ridge it matches statsmodels' ``OLSInfluence.cooks_distance``
       at the last row of the prefix. ``ewridge``, ``rls`` and ``kalman`` only.
   * - ``emit_dfbetas``
     - ``dfbetas``
     - Per-coefficient DFBETAS on every row, laid out as a ``List(Float64)``
       matching ``coef`` (and unnested as ``dfbetas_<slot>_<term>``), in the
       caller's original feature units even under ``standardize=True``,
       sharing ``influence_half_life``. Run once with no ridge it matches
       statsmodels' ``OLSInfluence.dfbetas`` at the last row of the prefix.
       ``ewridge``, ``rls`` and ``kalman`` only.
   * - ``emit_feature_health``
     - ``spread_ratio_<feature>``, ``mean_shift_<feature>``, once per
       instance and feature
     - Each feature's EW standard deviation at ``feature_health_half_life``
       over its standard deviation at four times it, and the two means'
       difference in units of the slower one's deviation, read before the
       row: about 1 and 0 for a steady feature. A feed that stopped, its
       last value carried forward, shows as a ratio falling toward 0; a
       feature that moved, as a shift. Refused where its memory is ``inf``
       (run once, with no window), where both memories would be the whole
       stream. On docs/DATA-QUALITY.md's frozen feed (a half-life of
       20) the held feature's ratio fell below 0.5 2.9 half-lives in, and
       ``rls``'s slope passed 1, winding up, 52.6 half-lives in. At a
       half-life of 200, clean features read a ratio outside 0.5 to 2 on no
       row (independent or AR(1) at 0.95); a move of one spread read
       ``|mean_shift| > 0.3`` on every stream within 190 rows, where an
       AR(1) feature at 0.95 read it on 6% of rows and above 0.5 on 0.03%.
   * - ``feature_ks_window_rows``, ``feature_ks_recent_rows``
     - ``ks_stat_<feature>``, ``ks_p_<feature>``, once per instance and
       feature
     - Two-sample Kolmogorov-Smirnov statistic and two-sided p-value
       comparing the oldest ``feature_ks_window_rows - feature_ks_recent_rows``
       positive-weight values of each feature against the newest
       ``feature_ks_recent_rows``, read before the row is learned. Independent of
       ``emit_feature_health`` and works under ``half_life=inf``; null until
       ``feature_ks_window_rows`` positive-weight rows have been seen. The
       p-value is exact at equal sizes, and at unequal sizes while the
       lattice pass takes at most ``2^18`` steps (the larger sample times
       about ``2 D`` of the smaller: a lopsided split stays exact); past it,
       Smirnov's limit with Stephens' correction, within 1% to 6% of the
       exact value at p from 0.5 to 0.01 on balanced splits and 0.9 times it
       at ``p = 1e-4``. The test's null is two i.i.d. samples: a persistent
       feature reads as a shift on many rows (``ks_p < 0.01`` on 1.6% of rows
       of an i.i.d. feature, the rows' tests overlapping, 10% at AR(1) 0.5,
       52% to 62% at 0.9 and 66% to 80% at 0.95, at windows of 60 and 600).
       The rings hold ``8 * feature_ks_window_rows * k`` bytes a group, held
       to ``max_state_bytes`` (256 KiB by default).
   * - ``feature_ks_window_size``, ``feature_ks_recent_span``
     - ``ks_stat_<feature>``, ``ks_p_<feature>``, once per instance and
       feature, and ``ks_n_ref``, ``ks_n_recent`` once per instance
     - The same test over spans of the clock: a number of clock units, or
       a duration on a temporal clock, read off each row's exact stamp. The
       recent sample is the learned rows of age under
       ``feature_ks_recent_span``, the reference the rest of age under
       ``feature_ks_window_size``; a row exactly a span old has left it, so
       on the row clock a span of ``R`` holds the ``R - 1`` rows before this
       one. There is no fullness guard: the p-value is exact at every pair
       of sizes from (1, 1) up, and a small pair says so itself, since the
       smallest p it can reach is ``2 / C(n1 + n2, n1)`` (0.1 at 3 and 3).
       So the two fields are null only where a sample is empty, and
       ``ks_n_ref`` and ``ks_n_recent`` give the sizes, without which
       ``ks_stat`` is not comparable between rows. Every feature's ring
       takes the same rows. They hold ``8 * k + 32`` bytes a row, checked
       as each row comes: a warning past half of the instance's share of
       ``max_state_bytes``, and a refusal of the chunk at it. A p-value read
       on every row of overlapping windows is not a level-alpha test of the
       stream: the rows' tests share their rows, so flags come in runs, and
       the test's null is two i.i.d. samples, which a persistent feature is
       not.

.. rubric:: Errors

A builder raises ``TypeError`` for a name that is not a str, a keyword it has
not got, or a value of the wrong shape, naming the parameter and what it
takes::

    spec "m": max_rows_between_coefs must be an int, got float 1.5

It raises ``ValueError``, naming the spec, the parameter and the value, for a
value the model refuses:

- a count below 0, or below 1 for a count there must be one of (``lags``,
  ``cross_lags``, ``resid_autocorr_lag``, ``ljung_box_lags``, ``k``,
  ``shards``, ``gram_threads``, ``max_iter``, ``max_clusters``, the
  ``*_every_rows`` counts and the ``max_rows_between_*`` caps), or past what
  the Rust side holds it in (``2^32 - 1`` for the ``max_rows_between_*`` caps,
  ``max_iter``, ``update_every_rows`` and ``split_merge_every_rows``;
  ``2^64 - 1`` for the other counts), or ``NaN`` anywhere;
- a count that sizes memory before the first row past its ceiling:
  ``n_perm`` past 2^20, ``kmeans``' ``k`` past 2^16 and ``hmm``'s past
  2^28; and where no
  ``max_state_bytes`` is written, a lag or a refit's rows past 2^20,
  ``horizon_rows`` past 2^19, a ``kmeans``, ``hmm`` or ``bocpd`` warm-up
  buffer past 256 MiB, ``rcov``'s lagged products past 256 MiB. A written
  ``max_state_bytes`` lifts each of the latter to what it holds;
- ``inf`` where it means nothing (it is allowed where it does -- ``half_life``,
  ``average_eta``, ``selection_half_life``, ``max_error_inflation``, ``window_budget``,
  each diagnostic's ``*_half_life`` and the model parameters that say so);
- neither ``half_life`` nor ``lam`` on a model that decays (all but
  ``seqtest``, ``audit``, ``rcov``, ``corrchange`` and ``bocpd``), or both; a
  ``lam`` outside ``(0, 1]``, and an empty ``half_life`` grid or one that
  repeats a value;
- ``clock`` without ``gap_cap``, or a ``gap_cap`` of ``0`` or ``inf``;
- a ``session_gap`` below 0 or infinite, and ``session`` without
  ``session_gap`` unless ``group_close = "session"``;
- ``group_close`` without ``group``, beside ``embargo`` or beside a window
  target, and ``group_close = "session"`` without ``session`` or beside
  ``session_gap``;
- ``emit_drift`` with a ``clock`` and no ``drift_threshold``, under
  ``drift_kind`` ``"page_hinkley"`` or ``"cusum"``;
- a ``drift_options`` key the ``drift_kind`` does not read, ``drift_delta``
  or ``drift_threshold`` beside a kind that does not read them, and a
  ``"ddm"`` or ``"eddm"`` without ``error_above`` or ``error_above_sigma``, or with both;
- a window target beside ``group`` without ``clock``;
- a column listed twice, or as both target and feature;
- a ``min_weight`` list whose length is not the number of targets, and a
  ``min_weight`` of ``inf``, which would withhold every row for good;
- ``emit_selected`` or ``emit_averaged`` with one slot per target;
- ``emit_feature_health`` on a model with no features (``holt``);
- a level outside ``(0, 1)``, or an option not in the list the message
  gives;
- and each model's own rules, which its builder lists.

A parameter whose switch is off is refused rather than ignored:

- ``drift_delta``, ``drift_threshold``, ``drift_kind``, ``drift_options``
  or ``drift_action = "reset"`` without ``emit_drift``;
- ``average_eta`` without ``emit_averaged``, and ``selection_half_life``
  without ``emit_selected`` or ``emit_averaged``;
- ``error_inflation_form`` on a model whose noise gate does not read it
  (all but ``ewridge``, ``ar``, ``vector_ar`` and ``hawkes``);
- ``resid_autocorr_lag`` without ``emit_autocorr``;
- a diagnostic's ``*_half_life``, its lags (``robust_se_lags``,
  ``ljung_box_lags``, ``arch_lm_lags``), or ``white_interaction_terms``,
  without its switch;
- ``long_half_life`` without ``session_shrink``;
- ``session_gap`` without ``session``;
- ``gap_cap`` or ``restart_after_step_back`` without ``clock``;
- ``conformal_rate`` without ``conformal``, and ``horizon_rows`` or
  ``horizon_span`` without a diagnostic that reads it, ``horizon_span``
  without a clock or beside ``horizon_rows``, and ``robust_se_span`` without
  ``emit_robust_se`` or beside ``robust_se_lags``, and ``hac_kernel`` where
  no horizon is read;
- ``snapshot_every``, ``max_rows_between_snapshots``, ``window_budget`` or
  ``closed = "both"`` without ``window_size``;
- ``sgd``'s ``huber_delta``, ``huber_scale``, ``huber_scale_half_life``,
  ``huber_refit_rows``, ``refit_budget``, ``quantile`` or ``eps`` beside a loss
  that does not use it, its ``strict_binary`` beside a loss other than
  ``"logistic"``, and its ``power`` beside a schedule other than
  ``"inv_scaling"``;
- ``ftrl``'s ``strict_binary`` beside ``loss = "squared"``;
- ``holt``'s ``trend_half_life`` beside ``trend = False``;
- ``kmeans``' ``dead_frac`` above 0 beside ``split_merge = 0``, and its and
  ``micro``'s ``scale_floor`` beside ``standardize = False``;
- ``bocpd``'s ``robust_beta`` beside ``covariance_type = "full"``;
- ``hmm``'s ``transition`` or ``transition_prior`` beside ``tvtp_coef``, and
  its ``warm_rows``, ``init`` or ``seed`` beside given ``means`` and
  ``covs``;
- ``rcov``'s ``bandwidth``, ``max_bandwidth`` or ``jitter`` under a kind other
  than ``"kernel"``, and its ``theta`` or ``preavg_rows`` under one other than
  ``"preavg"``;
- ``kalman``'s ``coef_half_life`` beside ``q``, which it would derive;
- and ``coef_every`` or ``max_rows_between_coefs`` on a model that reports
  no coefficients.

Names and lists are checked too: a feature set named twice, a column twice in
one set, an empty set, an empty ``feature_sets`` or ``blocks``, an empty target
name, an empty ``mahal_quantiles`` or ``resid_quantiles``, and a ``ridge``
value listed twice. So is a spec named ``""``, ``"spec"`` or ``"group"``, names
the bank's tables use for their own columns.

A spec that came back from a builder is valid. One edited afterwards is
checked again wherever it is used, and a key no spec has is refused there
rather than ignored. Every way in checks a spec the same way, so a spec one of
them refuses is refused by all of them. :class:`rheon.polars.ModelBank`,
:func:`output_fields`, :func:`output_index`, :func:`coef_fields` and a run
config each fill its defaults and build its models.
"""

from rheon._spec import (
    amf_classifier,
    amf_regressor,
    ar,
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
    ew_class,
    ew_cov,
    ewm_moments,
    ewridge,
    expectile,
    ftrl,
    garch,
    glm,
    gmm,
    half_space_trees,
    hawkes,
    hmm,
    hoeffding_tree_classifier,
    hoeffding_tree_regressor,
    holt,
    huber,
    isotonic,
    kalman,
    kmeans,
    krls,
    lasso,
    marginal,
    micro,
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
    spectral,
    tdigest,
    to_json,
    vector_ar,
)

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
    "tdigest",
    "ddsketch",
    "spectral",
    "isotonic",
    "krls",
    "vector_ar",
    "hoeffding_tree_classifier",
    "hoeffding_tree_regressor",
    "amf_classifier",
    "amf_regressor",
    "bandit",
    "half_space_trees",
    "random_cut_forest",
    "sarima",
    "to_json",
]
