``rheon.polars.stream``
=======================

.. automodule:: rheon.polars.stream
   :no-members:

.. autodata:: rheon.polars.stream.ROLE

Streaming transforms
--------------------

Compute clock-aware window formulas, materialize delayed target schedules,
align asynchronous series onto refresh-time grids, merge clock-ordered feeds,
and aggregate rows into exact threshold bars.

.. entries:: stream

Atomic checkpoints
------------------

Save multiple pipeline stages (stream operators and banks) into one atomic
checkpoint file and reload each stage's state bytes.

.. entries:: stream-checkpoint
