"""Exception hierarchy for rheon.

Each exception inherits from the standard Python class matching the failure:
:class:`WrongTypeError` subclasses ``TypeError``, :class:`RefusedValueError`
subclasses ``ValueError``, and :class:`OutputColumnNotFoundError` subclasses
:class:`ColumnNotFoundError`.

This module requires no Polars installation. Importing :mod:`rheon.polars`
activates Polars-parented subclasses of :class:`ColumnNotFoundError` and
:class:`OutputColumnNotFoundError` (defined in ``rheon.polars._errors``) that
also inherit from ``polars.exceptions.ColumnNotFoundError``, so handlers
catching either class catch missing-column errors raised on Polars paths.
"""

# Nothing here imports the rest of the package, so the extension can raise
# these by name (crates/rheon-py/src/lib.rs, `errors_class`, through
# `flavoured`).

from __future__ import annotations

import sys
from typing import cast

__all__ = [
    "ColumnNotFoundError",
    "OutputColumnNotFoundError",
    "RefusedValueError",
    "WrongTypeError",
]

#: The module that holds the Polars-parented classes, once `rheon.polars`
#: has imported it.
_POLARS_ERRORS = "rheon.polars._errors"


def flavoured(name: str) -> type[Exception]:
    """The class ``name`` that a raise should use: the Polars-parented one
    of ``rheon.polars`` once that is imported, where it defines one, and
    this module's otherwise. A dict lookup, so the extension can call it on
    every refusal (crates/rheon-py/src/lib.rs, ``errors_class``)."""
    polars_errors = sys.modules.get(_POLARS_ERRORS)
    cls = getattr(polars_errors, name, None) if polars_errors is not None else None
    return cast(type[Exception], cls if cls is not None else globals()[name])


class ColumnNotFoundError(ValueError):
    """Exception raised when a required column is missing from the input frame.

    Use this class (or ``ValueError``) to catch missing-column errors raised
    by :class:`~rheon.polars.ModelBank`, :mod:`rheon.polars.stream`, and
    :mod:`rheon.polars.eval`. For a missing spec output column, catch its
    subclass :class:`OutputColumnNotFoundError`.

    For spec inputs, the message names the spec, the column's role (target,
    feature, clock, session, weight, group, or ``label``), the missing column,
    and the columns present. :func:`rheon.polars.stream.embargo` and
    :func:`rheon.polars.stream.refresh_time` raise this error for missing
    clock or group columns, while :func:`rheon.polars.stream.with_windows`
    raises a plain ``ValueError``. :mod:`rheon.polars.eval` raises it for a
    missing ``group``, ``clock``, or ``weight`` column, and for a missing
    target column when ``spec`` is a spec dict (raising a plain ``ValueError``
    when ``spec`` is a string).

    When :mod:`rheon.polars` is imported, Polars calls raise
    :class:`rheon.polars.ColumnNotFoundError`, which inherits from this class,
    ``ValueError``, and ``polars.exceptions.ColumnNotFoundError``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        try:
            bank.fit_predict(df.drop("x1"))
        except rheon.ColumnNotFoundError as e:   # or rp.ColumnNotFoundError, or ValueError
            print(type(e).__name__, str(e).split(",")[0])

    .. code-block:: text

        ColumnNotFoundError spec "ridge": feature column "x1" is not in the input

    .. rubric:: See also

    - :class:`OutputColumnNotFoundError`, for a missing spec output column in
      :mod:`rheon.polars.eval`.
    - :class:`rheon.polars.ColumnNotFoundError`, the Polars-parented subclass.
    """


class OutputColumnNotFoundError(ColumnNotFoundError):
    """Exception raised when a spec's output column is missing from an evaluated frame.

    Use this class to handle missing model output columns separately from
    missing input columns. It inherits from :class:`ColumnNotFoundError` (and
    on Polars paths from ``polars.exceptions.ColumnNotFoundError``), so
    handlers catching :class:`ColumnNotFoundError` or ``ValueError`` also
    catch it.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        try:
            rp.eval.metrics(df, "ridge")   # a frame without the bank's output
        except rheon.OutputColumnNotFoundError as e:
            print(type(e).__name__)

    .. code-block:: text

        OutputColumnNotFoundError

    .. rubric:: See also

    - :func:`rheon.polars.eval.metrics` and the other scoring functions in
      :mod:`rheon.polars.eval`.
    - :class:`ColumnNotFoundError`, its parent class for any missing column.
    """


class WrongTypeError(TypeError):
    """Exception raised when an argument or column has an unsupported type.

    Raised for type mismatches such as a float where an integer is required, a
    single spec dict where a list of specs is required, a string column where
    a numeric column is required, or an unsupported Polars dtype such as
    ``UInt128``. It inherits from ``TypeError``.

    .. rubric:: Examples

    .. code-block:: python

        spec = rp.spec.ewridge("m", targets=["y"], features=["x0"], half_life=50.0)
        try:
            rp.ModelBank(spec)                   # one spec, not a list of them
        except TypeError as e:
            print(type(e).__name__, str(e).split(".")[0])

    .. code-block:: text

        WrongTypeError ModelBank: specs must be a list of specs, but it is one spec

    .. rubric:: See also

    - :class:`RefusedValueError`, for out-of-range values or incompatible
      parameter combinations.
    """


class RefusedValueError(ValueError):
    """Exception raised when a parameter value or combination of settings is refused.

    Raised when a numeric setting falls outside its valid domain or when two
    settings conflict, such as ``reverse=True`` without ``window_size``. It
    inherits from ``ValueError``.

    .. rubric:: Examples

    .. code-block:: python

        try:
            rp.ops.ewm_mean("x", half_life=10.0, reverse=True)   # no window_size
        except ValueError as e:
            print(type(e).__name__, str(e).split(",")[0])

    .. code-block:: text

        RefusedValueError rp.ops.ewm_mean: reverse=True needs window_size

    .. rubric:: See also

    - :class:`WrongTypeError`, for values or columns of the wrong type.
    """
