"""Streaming and online models for Polars.

One Rust engine runs three ways with identical results:

1. inside a Polars query (``lf.rheon.fit_predict(specs)`` streams chunks when
   the query executes, and ``df.rheon.fit_predict(specs)`` fits an in-memory
   frame);
2. through :class:`ModelBank`, fed chunks from a loop or a query
   (:meth:`ModelBank.fit_predict_batches`, :meth:`ModelBank.fit`) while
   keeping memory bounded by model state rather than stream length;
3. from the ``rheon`` command line over Parquet, Arrow IPC, CSV, or NDJSON
   files with savable and resumable state (`docs/RUNNER.md
   <https://github.com/rheon-dev/rheon/blob/main/docs/RUNNER.md>`_).

Each spec (:mod:`rheon.spec`) names a model, its input columns, and its time
settings, and adds one output column named after the spec. A target may be a
column name, a renamed column (:func:`target`), or a :class:`FormulaTarget`
containing a forward-looking window operator. To predict a derived same-row
quantity, compute it first with Polars' ``with_columns`` before the bank.

Companion modules:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - module
     - what it provides
   * - :mod:`rheon.polars.eval`
     - evaluation scores, interval and classification metrics, streaming sums,
       model comparisons, and grid search
   * - :mod:`rheon.gram`
     - pooling, subsetting, solving, and diagnosing exported Grams
   * - :mod:`rheon.polars.stream`
     - streaming pre-bank transforms: window runs, embargoes, refresh-time
       alignment, clock merges, activity bars, and multi-stage checkpoints
   * - :mod:`rheon.polars.ops`
     - window operators, row-wise root solving, seasonality and STL/MSTL
       decompositions, open-hours clocks, and spline/hinge basis expansions
   * - :mod:`rheon.corr`
     - correlation-matrix repair, shrinkage, spectral structure, and noise tests
   * - :mod:`rheon.polars.sim`
     - seeded correlation-regime simulator with ground truth

**Unified error contract:**

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - condition
     - exception raised
   * - unreadable or unwritable file
     - matching ``OSError`` subclass (``FileNotFoundError``,
       ``PermissionError``, ...) naming the path
   * - missing input column named by a spec or call
     - :class:`ColumnNotFoundError` (inherits from ``ValueError`` and
       ``polars.exceptions.ColumnNotFoundError``)
   * - missing spec output column in :mod:`rheon.polars.eval`
     - :class:`OutputColumnNotFoundError` (subclass of
       :class:`ColumnNotFoundError`)
   * - wrong argument or column type
     - ``TypeError`` or its subclass :class:`WrongTypeError`
   * - out-of-range value or incompatible setting combination
     - ``ValueError`` or its subclass :class:`RefusedValueError`
   * - unknown spec name or out-of-range spec index on a bank
     - ``KeyError`` or ``IndexError``
   * - concurrent access to one bank from multiple threads
     - ``RuntimeError``

Inside a Polars lazy query, exceptions arrive wrapped in Polars'
``ComputeError`` on py-polars 1.x and directly on 2.0. A refused or aborted
run never overwrites an existing state file, and a refused chunk leaves the
bank unchanged except in the two partial-chunk cases noted in
:meth:`ModelBank.fit_predict`.

.. rubric:: See also

- `Feature index
  <https://github.com/rheon-dev/rheon/blob/main/docs/FEATURES.md>`_, a
  one-line catalog of every public model, function, and setting.
- `Highlights
  <https://github.com/rheon-dev/rheon/blob/main/docs/HIGHLIGHTS.md>`_, four
  end-to-end streaming workflows.
"""

# ruff: noqa: E402  (the imports below follow the docstring and the gate on purpose)
# The gate: `rheon` needs no Polars, and this module is the part that does, so
# it says how to install it rather than failing on the first Polars name.
try:
    import polars as _polars
except ImportError:
    raise ImportError(
        "rheon.polars: this module runs on Polars, which is not installed. Install it "
        'with the extra: pip install "rheon[polars]".'
    ) from None
del _polars

# `rp.ColumnNotFoundError`, `rp.OutputColumnNotFoundError` and
# `rp.UnstableWarning` are the Polars-parented subclasses: once their modules
# are imported, the extension and `warn_unstable` raise them
# (`rheon._errors.flavoured`). The other names are `rheon`'s own objects.
from rheon import __version__, corr, gram, spec
from rheon._errors import RefusedValueError, WrongTypeError
from rheon._renamed import moved_function, renamed_function
from rheon._rheon import (
    ArrowStruct,
    native_version,
    schema_version,
)
from rheon._spec import BracketTarget, FormulaTarget, Target, target
from rheon._threads import thread_pool_size
from rheon._warnings import (
    ReadinessWarning,
    RheonDeprecationWarning,
    RheonWarning,
)
from rheon.polars import (
    _frame,  # noqa: F401  (registers the frame namespaces)
    eval,
    ops,
    sim,
    stream,
)
from rheon.polars._bank import ModelBank
from rheon.polars._errors import ColumnNotFoundError, OutputColumnNotFoundError
from rheon.polars._frame import (
    ConsumedSourceWarning,
    OrderNotGuaranteedWarning,
    fit_predict,
    predict,
    unnest,
)
from rheon.polars._warnings import UnstableWarning

# The window operators live in `rp.ops`. The seven a release had at the root
# stay there as forwards that warn, naming the `rp.ops` path, until the next
# major release; the old names of `ewm_*(reverse=True)` refuse the call there
# as they do in `rp.ops`. Each is kept out of `__all__`, so the reference and
# the API snapshot show the `rp.ops` path alone.
ewm_mean = moved_function("rp.ewm_mean", "rp.ops.ewm_mean", ops.ewm_mean)
ewm_quantile = moved_function("rp.ewm_quantile", "rp.ops.ewm_quantile", ops.ewm_quantile)
ewm_rate = moved_function("rp.ewm_rate", "rp.ops.ewm_rate", ops.ewm_rate)
ewm_std = moved_function("rp.ewm_std", "rp.ops.ewm_std", ops.ewm_std)
ewm_sum = moved_function("rp.ewm_sum", "rp.ops.ewm_sum", ops.ewm_sum)
ewm_var = moved_function("rp.ewm_var", "rp.ops.ewm_var", ops.ewm_var)
increment = moved_function("rp.increment", "rp.ops.increment", ops.increment)
rewm_mean = renamed_function("rp.rewm_mean", "rp.ops.ewm_mean(..., reverse=True)")
rewm_sum = renamed_function("rp.rewm_sum", "rp.ops.ewm_sum(..., reverse=True)")
rewm_rate = renamed_function("rp.rewm_rate", "rp.ops.ewm_rate(..., reverse=True)")

__all__ = [
    "ops",
    "ArrowStruct",
    "ColumnNotFoundError",
    "ConsumedSourceWarning",
    "ModelBank",
    "OrderNotGuaranteedWarning",
    "OutputColumnNotFoundError",
    "RheonDeprecationWarning",
    "RheonWarning",
    "ReadinessWarning",
    "RefusedValueError",
    "UnstableWarning",
    "WrongTypeError",
    "__version__",
    "corr",
    "eval",
    "fit_predict",
    "gram",
    "native_version",
    "predict",
    "schema_version",
    "sim",
    "spec",
    "stream",
    "target",
    "FormulaTarget",
    "BracketTarget",
    "Target",
    "thread_pool_size",
    "unnest",
]
