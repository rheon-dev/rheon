rheon
=====

API reference for rheon, generated directly from the package docstrings. For an
introduction and conceptual overview, start with the `README
<https://github.com/rheon-dev/rheon#readme>`_. Install the Polars integration
with ``pip install "rheon[polars]"`` and import it as
``from rheon import polars as rp``.

rheon fits sixty-six streaming models across seven families for `Polars
<https://pola.rs>`_—linear and robust regression, forecasting, trees,
covariance, volatility, distributions, clustering, classification, sequential
testing, regimes, bandits, and anomaly detection—on streams too large to hold
in memory. The Rust core runs identically inside a Polars query
(``lf.rheon.fit_predict(specs)``), over explicit chunks via
:class:`~rheon.polars.ModelBank`, or from the ``rheon`` command line. Every row
is predicted out-of-sample before its target is learned.

Each module page groups its public functions and classes by family and links to
one reference page per symbol. See the `feature index
<https://github.com/rheon-dev/rheon/blob/main/docs/FEATURES.md>`_ for a
one-line catalog of every symbol, `MODELS.md
<https://github.com/rheon-dev/rheon/blob/main/docs/MODELS.md>`_ for the full
model catalog and equations, and the `highlights page
<https://github.com/rheon-dev/rheon/blob/main/docs/HIGHLIGHTS.md>`_ for
end-to-end examples.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Page
     - What it documents
   * - :doc:`rheon`
     - :class:`~rheon.polars.ModelBank`, top-level helpers (``fit_predict``,
       ``predict``, ``unnest``, ``target``, ``ArrowStruct``), exceptions,
       warnings, threading, and version info
   * - :doc:`spec`
     - All sixty-six model builders (plus online ensemble wrappers) grouped
       into seven families, shared keyword TypedDicts, schema/coefficient
       helpers, and JSON export
   * - :doc:`namespaces`
     - ``lf.rheon`` and ``df.rheon`` Polars namespaces for running banks and
       streaming window formulas directly on frames
   * - :doc:`stream`
     - Streaming transforms before or beside a bank (``with_windows``,
       ``embargo``, ``refresh_time``, ``merge``, ``bars``) and atomic
       multi-stage checkpoints
   * - :doc:`ops`
     - Streaming window, profile, cross-group, and row operators, equation
       inversion, seasonality, open-hours clocks, and spline/hinge basis
       expansions
   * - :doc:`eval`
     - Out-of-sample regression, interval, and classification metrics (eager or
       chunked via ``sums``), prediction-comparison tests, and grid search
   * - :doc:`gram`
     - Offline pooling, subsetting, ridge/QP/LARS/lasso solving, inference, and
       collinearity diagnostics on exported Grams
   * - :doc:`corr`
     - Correlation matrix repair (Higham nearest, Ledoit-Wolf shrinkage),
       summaries, Marchenko-Pastur noise edges, proper scoring rules, and Epps
       de-attenuation
   * - :doc:`sim`
     - Seeded regime-switching correlation stream simulator with ground truth

.. toctree::
   :maxdepth: 2
   :hidden:

   rheon
   spec
   namespaces
   stream
   ops
   eval
   gram
   corr
   sim
