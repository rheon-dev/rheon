"""The data audit's builder, :func:`audit`: a part of :mod:`rheon._spec`
in a file of its own, keeping that one under ``tests/test_repo_hygiene.py``'s
250 KB cap for a source file. :mod:`rheon.spec` documents it with the
rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common, _mirror_target
from rheon._spec_words import _listed, quoted, refusal


@_checked
def audit(
    name: str,
    *,
    columns: list[str],
    pairs: bool = False,
    distinct_cap: int | None = None,
    distinct_precision: int | None = None,
    distinct_window_rows: int | None = None,
    distinct_window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Single-pass stream quality audit that records column statistics without fitting a model.

    Use it to catch data issues before or alongside modeling, such as sentinel codes,
    stale repeated feeds, heavy tails, or non-stationary levels. Run it alone or in a
    bank beside models and inspect findings with :meth:`rheon.polars.ModelBank.check`
    and :meth:`rheon.polars.ModelBank.audit`. Use :meth:`~rheon.polars.ModelBank.describe`
    for basic column statistics on models you have already fitted.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``group``, and ``session``) are
    documented in :mod:`rheon.spec`, and ``gap_cap`` is required with ``clock`` to define
    the gap threshold. An audit takes ``columns`` instead of ``targets`` and
    ``features``, ignores ``fit_intercept``, and refuses ``half_life``, ``lam``,
    ``weight``, ``embargo``, ``label_clock``, ``min_weight``, and ``group_close``
    because nothing decays, predicts, or drops closed groups. This model's own
    parameters:

    ``columns``
        Non-empty list of unique column names to audit. Reported with role ``"feature"``
        in :meth:`~rheon.polars.ModelBank.describe`. Required.
    ``pairs``
        Track pairwise correlation and exact-equality counts for
        :meth:`~rheon.polars.ModelBank.check`'s ``duplicate`` finding. Memory and
        per-row work grow as ``k^2`` for ``k`` columns. Default ``False``.
    ``distinct_cap``
        Number of exact value counters kept per column, from 1 to 65,536. Past this cap,
        counters switch to a Misra-Gries summary bounded within ``n / (distinct_cap + 1)``.
        Default ``None`` uses 256 counters (reliably flagging sentinels on 3% of rows).
    ``distinct_precision``
        Precision ``p`` (8 to 16) for a per-column HyperLogLog++ sketch with ``m = 2^p``
        registers (relative standard error near ``1.04 / sqrt(m)``). When set,
        :meth:`~rheon.polars.ModelBank.audit` adds ``approx_n_unique`` and
        ``fit_predict`` emits out-of-sample ``approx_n_unique_<col>`` as ``Int64``.
        Default ``None`` disables the sketch.
    ``distinct_window_rows``
        Restrict the HyperLogLog++ sketch to the latest this many rows (at least 1,
        counting null rows too). Other audit counts remain whole-stream. Requires
        ``distinct_precision`` and is mutually exclusive with ``distinct_window_size``.
        Default ``None``.
    ``distinct_window_size``
        Restrict the HyperLogLog++ sketch to rows within this span on the raw clock, in
        clock units (or a duration such as ``"5m"`` on a temporal clock). Other audit
        counts remain whole-stream. Requires ``distinct_precision`` and is mutually
        exclusive with ``distinct_window_rows``. Default ``None``.
    ``closed``
        Boundary inclusion for ``distinct_window_size``: ``"right"`` (default, drops
        rows at exact age ``distinct_window_size``) or ``"both"`` (keeps them). Refused
        without ``distinct_window_size``.
    ``max_state_bytes``
        Maximum state size per group in bytes (default ``None``, applying a 256 KB cap
        to the HyperLogLog++ sketch alone; setting an explicit byte cap bounds the whole
        audit state). Issues a readiness warning past half and refuses a row atomically
        before exceeding the cap. See Notes for sliding-sketch memory sizing.

    .. rubric:: Output

    One output column, named after the spec. Without ``distinct_precision``, each row
    holds ``weight_sum`` alone (the number of rows seen before this one). With
    ``distinct_precision``, each row also holds out-of-sample ``approx_n_unique_<col>``
    per column. `docs/OUTPUTS.md#audit
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#audit>`_ lists field
    types. Full counts are read via :meth:`rheon.polars.ModelBank.audit` (``table``
    ``"columns"``, ``"pairs"``, or ``"clock"``) and diagnosed by
    :meth:`rheon.polars.ModelBank.check`.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` or ``features`` is passed.
    - ``ValueError`` for empty or duplicate ``columns``, refused shared parameters
      (``half_life``, ``lam``, ``weight``, ``embargo``, ``label_clock``, ``min_weight``,
      ``group_close``), ``distinct_cap`` outside ``1..65536``, ``distinct_precision``
      outside ``8..16``, window options without ``distinct_precision`` or set together,
      ``distinct_window_rows < 1``, non-positive or non-finite ``distinct_window_size``,
      ``closed="both"`` without ``distinct_window_size``, or ``max_state_bytes`` of 0 or
      smaller than fixed state.

    .. rubric:: Update equation

    Each value ``x`` is classified as null, NaN, ``+inf``, ``-inf``, finite past
    ``1e100`` in magnitude, or usable. Usable values advance central sums ``M2``,
    ``M3``, and ``M4`` (with prior usable count ``n``) by Terriberry's one-pass
    recursion:

    .. code-block:: text

        n' = n + 1      d = x - mean      e = d / n'      t = d * e * n
        mean' = mean + e
        M4' = M4 + t * e^2 * (n'^2 - 3 n' + 3) + 6 e^2 * M2 - 4 e * M3
        M3' = M3 + t * e * (n' - 2) - 3 e * M2
        M2' = M2 + t

    Distinct counts use exact counters up to ``distinct_cap`` and Misra-Gries decrement
    thereafter. When ``distinct_precision`` is set, usable values (mapping ``-0.0`` to
    ``0.0``) hash via SplitMix64 into register ``j`` (low ``p`` bits) and leading-zero
    rank ``rho`` (remaining ``64 - p`` bits plus one). With ``V`` zero registers and
    ``alpha_m = 0.7213 / (1 + 1.079 / m)``, cardinality follows HyperLogLog++ linear
    counting ``m * ln(m / V)`` below the precision threshold and empirical bias-corrected
    ``E = alpha_m * m^2 / sum_j 2^(-M_j)`` above it. Under ``distinct_window_rows`` or
    ``distinct_window_size``, each register keeps a Pareto frontier of ``(rho, stamp)``
    pairs and expires old entries before reading.

    .. rubric:: Examples

    This example plants ``-999`` on 5% of a column beside a random walk and prints the
    findings from :meth:`~rheon.polars.ModelBank.check`:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(4)
        x = rng.standard_normal(10_000)
        x[rng.random(10_000) < 0.05] = -999.0          # a sentinel on a twentieth of the rows
        level = np.cumsum(rng.standard_normal(10_000))  # a level, where a change was meant
        pl.DataFrame({"x": x, "level": level}).write_parquet("feed.parquet")

        audit = rp.spec.audit("audit", columns=["x", "level"])
        bank = rp.ModelBank([audit])
        bank.fit(pl.scan_parquet("feed.parquet"))      # count every row, keep no output
        for r in bank.check().iter_rows(named=True):
            print(f"{r['column']}: {r['code']} ({r['value']:.3g})")

    .. code-block:: text

        level: random_walk (-1.99)
        x: sentinel (0.0437)
        x: heavy_tails (953)

    .. rubric:: See also

    - :meth:`rheon.polars.ModelBank.audit`, for per-column, pair, and clock tables.
    - :meth:`rheon.polars.ModelBank.check`, for automated data-quality findings.
    - :meth:`rheon.polars.ModelBank.describe`, for summary statistics on fitted models.

    .. rubric:: Notes

    **What it counts.** Every measurement except unusable-value tallies runs over usable
    values in stream order:

    .. list-table::
       :header-rows: 1
       :widths: 22 78

       * - measurement
         - definition
       * - unusable values
         - separate counts of nulls, NaNs, ``+inf``, ``-inf``, and finite values past
           ``1e100`` in magnitude
       * - moments
         - mean (kept to double-double precision), sample standard deviation
           (``ddof = 1``), biased skewness ``sqrt(n) M3 / M2^1.5``, excess kurtosis
           ``n M4 / M2^2 - 3``, minimum, and maximum via Terriberry's recursion
       * - repeats
         - exact counts up to ``distinct_cap`` unique values; beyond that, a Misra-Gries
           summary with error at most ``n / (distinct_cap + 1)``
       * - runs
         - longest consecutive run of one value, count of consecutive repeats, and
           independent-row baseline ``sum p_v^2``; unusable values break runs
       * - smallest change
         - smallest nonzero change between consecutive usable rows and count of steps
           matching it within rounding, separating discrete ticks from stale repeats
       * - persistence
         - lag-1 autocorrelation over consecutive usable pairs and Dickey-Fuller
           statistic ``(rho - 1) / se(rho)`` with intercept (matching ``statsmodels``
           ``adfuller`` with zero lags)
       * - robust scale
         - exact median and MAD while within ``distinct_cap``; otherwise a t-digest
           accurate to about 1% rank, plus largest robust z-score
           ``max(max - median, median - min) / (1.4826 * MAD)``
       * - pairs (``pairs=True``)
         - pairwise correlation and exact-equality count on rows where both columns are
           usable
       * - clock (with ``clock``)
         - uncapped clock steps classified as duplicates (0), gaps (past ``gap_cap``), or
           regular steps, plus regular-step mean, spread, coefficient of variation, and
           maximum (``Duration`` on temporal clocks)

    **Clock behavior and resets.** Unlike fitting models, ``audit`` counts unusable
    values rather than skipping them. A reset (``session_gap="reset"`` or a step back
    past ``restart_after_step_back``) clears runs and clock steps while keeping column
    counts; a step back clears any active distinct window. Numeric ``session_gap`` does
    not alter recorded clock gaps, and ``predict`` records nothing.

    **HyperLogLog++ memory sizing.** A plain sketch uses ``2^p`` bytes per column. Under
    a distinct window, each column uses ``8 * 2^p`` bytes for register heads and tails,
    a 64-entry lazy heap slack (1,024 bytes on rows, 3,072 bytes on a clock), plus 48
    bytes (rows) or 120 bytes (clock) per undominated entry (~0.74 entries per register
    at ``m`` distinct values, growing by ~0.5 per doubling). At ``p = 12`` on a clock
    window of one column, 256 KB holds roughly 1,500 distinct values in the window;
    raise ``max_state_bytes`` for multiple columns or larger windows.

    **Group merging.** ``ModelBank.audit(pooled=True)`` merges groups exactly for counts,
    moments (Pébay pairwise merge), runs, pairs, and clock tables (never creating runs
    or lag pairs across group boundaries). Past ``distinct_cap``, Misra-Gries summaries
    merge by summing error bounds (Agarwal et al. 2012) and t-digests recompress
    centroids. Plain HLL++ sketches and clock-column ``distinct_window_size`` sketches
    merge exactly within ``max_state_bytes``; row windows and non-clock windows emit
    null ``approx_n_unique`` when pooled.

    **Throughput and saved size.** Memory stays bounded at ~14 KiB per column plus 72
    bytes per pair at default settings. Measured via
    :meth:`~rheon.polars.ModelBank.fit_predict` on standard-normal frames (best of 7
    runs, Apple M4 Pro, load 22–24, Polars 2.0.0):

    .. list-table::
       :header-rows: 1
       :widths: 64 36

       * - workload
         - million rows per second
       * - 1 column, 100,000 rows (256 / 8,192 / 65,536 counters)
         - 9.3 / 9.4 / 9.1
       * - 10 columns, 500,000 rows
         - 1.71
       * - 10 columns, 500,000 rows with ``pairs=True``
         - 1.51
       * - ``ewridge`` on the same 10 columns (9 features, 1 target)
         - 4.4

    Saved state measured ~4.8 KB per column at 10 columns and ~4.7 KB per column at 50
    columns.
    """
    # Every problem at once, where several hold.
    who = f"spec {quoted(name)}"
    problems: list[Exception] = []
    if "features" in common:
        problems.append(
            TypeError(
                f"{who}: audit() takes no features, since columns names the columns it "
                "audits. Pass them as columns, and leave out features."
            )
        )
    if not columns:
        problems.append(
            ValueError(
                f"{who}: columns must name at least one column, but it is empty. List the "
                "columns to audit in columns."
            )
        )
    # Named here, in the builder's word: the shared check below says
    # `features`, which an audit does not take.
    twice = list(dict.fromkeys(c for i, c in enumerate(columns) if c in columns[:i]))
    if twice:
        listed = _listed([quoted(c) for c in twice])
        problems.append(
            ValueError(
                f"{who}: columns must name each column once, but it names {listed} more than "
                "once. Remove the repeats from columns."
            )
        )
    if problems:
        raise refusal(who, problems)
    # Each key is written only when given, as the Rust spec skips it when
    # absent: a spec from a TOML file that leaves it out saves the same bytes,
    # and the bank reports back the dict made here (`_SKIPPED_WHEN_ABSENT`).
    model: dict[str, Any] = {"type": "audit"}
    if pairs:
        model["pairs"] = True
    if distinct_cap is not None:
        model["distinct_cap"] = distinct_cap
    if distinct_precision is not None:
        model["distinct_precision"] = distinct_precision
    if distinct_window_rows is not None:
        model["distinct_window_rows"] = distinct_window_rows
    if distinct_window_size is not None:
        model["distinct_window_size"] = distinct_window_size
    if closed != "right":
        model["closed"] = closed
    targets = _mirror_target(name, "audit", columns, common, "it counts what is in", "columns")
    return _common(name, model, targets=targets, features=columns, **common)
