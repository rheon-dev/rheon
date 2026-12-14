``rheon``
=========

.. automodule:: rheon
   :no-members:

.. automodule:: rheon.polars
   :no-members:

Model bank and helpers
----------------------

Fit and score specs over queries, frames, or explicit chunks; unpack struct
outputs or exchange Arrow payloads; name targets and forward-window formulas;
and inspect thread-pool sizing and native/state schema versions.

.. entries:: bank

Exceptions
----------

Library exceptions, each subclassing the standard Python or Polars exception
matching the failure.

.. entries:: errors

Warnings
--------

:class:`~rheon.RheonWarning` and its specialized subclasses emitted for data
readiness, ordering hazards, single-use sources, deprecations, and unstable
APIs.

.. entries:: warnings
