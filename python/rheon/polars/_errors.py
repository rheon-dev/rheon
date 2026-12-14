"""Polars-parented exception classes raised by :mod:`rheon.polars`.

:class:`ColumnNotFoundError` and :class:`OutputColumnNotFoundError` inherit
from both :mod:`rheon`'s classes and ``polars.exceptions.ColumnNotFoundError``,
so handlers catching any of those classes or ``ValueError`` match missing
columns raised on Polars paths. :class:`WrongTypeError` and
:class:`RefusedValueError` are re-exported directly from :mod:`rheon`.
"""

# Importing this module is what turns `rheon._errors.flavoured` to these
# classes: `rheon.polars` imports it first, so the extension raises them on
# every Polars path (crates/rheon-py/src/lib.rs, `errors_class`).

from __future__ import annotations

import polars as pl

from rheon import _errors
from rheon._errors import RefusedValueError, WrongTypeError

__all__ = [
    "ColumnNotFoundError",
    "OutputColumnNotFoundError",
    "RefusedValueError",
    "WrongTypeError",
]


class ColumnNotFoundError(_errors.ColumnNotFoundError, pl.exceptions.ColumnNotFoundError):
    """Exception raised when a required column is missing from a Polars input.

    Inherits from :class:`rheon.ColumnNotFoundError`, ``ValueError``, and
    ``polars.exceptions.ColumnNotFoundError``, so catching any of them handles
    missing-column errors raised on Polars paths. For a missing spec output
    column, catch its subclass :class:`OutputColumnNotFoundError`.

    For spec inputs, the message names the spec, the column's role (target,
    feature, clock, session, weight, group, or ``label``), the missing column,
    and the columns present. :func:`rheon.polars.stream.embargo` and
    :func:`rheon.polars.stream.refresh_time` raise it for missing clock or
    group columns, whereas :func:`rheon.polars.stream.with_windows` raises a
    plain ``ValueError``. :mod:`rheon.polars.eval` raises it for a missing
    ``group``, ``clock``, or ``weight`` column, and for a missing target
    column when ``spec`` is a spec dict (raising a plain ``ValueError`` when
    ``spec`` is a string).

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        try:
            bank.fit_predict(df.drop("x1"))
        except pl.exceptions.ColumnNotFoundError as e:   # or rp.ColumnNotFoundError, or ValueError
            print(type(e).__name__, str(e).split(",")[0])

    .. code-block:: text

        ColumnNotFoundError spec "ridge": feature column "x1" is not in the input

    .. rubric:: See also

    - :class:`OutputColumnNotFoundError`, for a missing spec output column in
      :mod:`rheon.polars.eval`.
    - :class:`rheon.ColumnNotFoundError`, its Polars-free base class.
    """


class OutputColumnNotFoundError(ColumnNotFoundError, _errors.OutputColumnNotFoundError):
    """Exception raised when a spec's output column is missing from an evaluated Polars frame.

    Inherits from :class:`ColumnNotFoundError`,
    :class:`rheon.OutputColumnNotFoundError`, ``ValueError``, and
    ``polars.exceptions.ColumnNotFoundError``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        try:
            rp.eval.metrics(df, "ridge")   # a frame without the bank's output
        except pl.exceptions.ColumnNotFoundError as e:
            print(type(e).__name__)

    .. code-block:: text

        OutputColumnNotFoundError

    .. rubric:: See also

    - :func:`rheon.polars.eval.metrics` and the other scoring functions in
      :mod:`rheon.polars.eval`.
    - :class:`ColumnNotFoundError`, its parent class for any missing column.
    """
