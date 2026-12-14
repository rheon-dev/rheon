The ``rheon`` namespaces
========================

Importing :mod:`rheon.polars` registers the ``rheon`` namespace on
``pl.LazyFrame`` and ``pl.DataFrame``. Both expose ``fit_predict``,
``predict``, ``unnest``, and ``with_windows``: ``lf.rheon`` runs lazily inside
a streaming Polars query, while ``df.rheon`` evaluates eagerly on an in-memory
frame.

``lf.rheon`` / ``df.rheon``
---------------------------

.. automodule:: rheon.polars._frame
   :no-members:

.. entries:: namespaces
