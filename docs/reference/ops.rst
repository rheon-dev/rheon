``rheon.polars.ops``
====================

.. automodule:: rheon.polars.ops
   :no-members:

Window, cross-group, and row operators
--------------------------------------

Streaming Polars expressions over a clock evaluated by
:func:`~rheon.polars.stream.with_windows` (and forward target formulas inside
:class:`~rheon.polars.ModelBank`).

.. entries:: ops

Row-wise equation inversion
---------------------------

Solve monotone scalar equations row by row inside the streaming engine
alongside window operators.

.. entries:: ops-solve

Seasonality and decomposition
-----------------------------

Stateless fixed-period and calendar Fourier harmonics, plus streaming STL and
MSTL trend-seasonal decompositions.

.. entries:: ops-seasonal

Open-hours clocks
-----------------

Stateless expressions mapping wall timestamps onto active-hours clocks and
in-period flags for trading or operating schedules.

.. entries:: ops-calendar

Basis expansions
----------------

Stateless clamped B-splines, natural cubic splines, piecewise-linear hinges,
and polynomial interaction features for streaming regressions.

.. entries:: ops-basis
