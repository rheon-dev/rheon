``rheon.spec``
==============

.. automodule:: rheon.spec
   :no-members:

Regressions
-----------

Models that predict each target from the features, or from the target's own
past.

.. entries:: regressions

Robust regressions
------------------

Regressions whose fit an outlying row cannot pull far.

.. entries:: robust

Covariance and regimes
----------------------

Moments and correlations of a stream's columns, what the columns hold, and
which regime the stream is in.

.. entries:: covariance

Distributions
-------------

A distribution fitted to each target alone, with its quantiles and its expected
shortfalls, from exponentially weighted maximum likelihood.

.. entries:: distributions

Changepoints and sequential tests
---------------------------------

Tests that read a stream row by row and say when it has changed, or whether a
sign, or one spec against another, favors one side.

.. entries:: sequential

Clustering and classification
-----------------------------

Models that place each row in a cluster or a class.

.. entries:: clustering

Bandits and anomaly detection
-----------------------------

Models that choose an arm from context or score how anomalous each row is.

.. entries:: bandits-anomaly

Reading a spec's fields
-----------------------

The names of the fields a bank's output carries, and where each coefficient
sits in ``coef``.

.. entries:: fields

Specs for another program
-------------------------

A spec, or a list of them, as the JSON a Rust program reads to build the same
bank.

.. entries:: json

Typed keyword sets
------------------

The keywords every builder shares, as a typed dictionary a type checker can
read.

.. automodule:: rheon._kwargs
   :members:
   :undoc-members:
