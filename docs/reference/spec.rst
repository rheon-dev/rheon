``rheon.spec``
==============

.. automodule:: rheon.spec
   :no-members:

Regression models
-----------------

Predict numeric targets from features using least squares, Kalman filtering,
robust losses, stochastic gradient steps, factorization machines, generalized
linear models, censored Tobit regression, or monotone isotonic calibration.

.. entries:: regression

Forecasting, kernels, and trees
-------------------------------

Predict targets from their own history or latent dynamic factors, fit nonlinear
curves, online trees, and ensembles, or read the nearest rows of a window.

.. entries:: forecasting-trees

Covariance, moments, and dependence
-----------------------------------

Track running covariance, streaming principal components, higher-order moments,
pairwise screening tables, spectral power, data-quality audits, and nonlinear
dependence.

.. entries:: covariance-moments

Volatility, distributions, and sketches
---------------------------------------

Track conditional volatility, dynamic correlations, realized jump tests,
parametric densities, and streaming quantile sketches.

.. entries:: volatility-distributions

Clustering and classification
-----------------------------

Assign streaming rows to clusters or discrete classes.

.. entries:: clustering-classification

Sequential tests and regimes
----------------------------

Detect structural changes, regime switches, self-exciting point processes, and
anytime-valid sequential evidence row by row.

.. entries:: sequential-regimes

Bandits and anomaly detection
-----------------------------

Select contextual actions online or score how anomalous each incoming row is.

.. entries:: bandits-anomaly

Reading output and coefficient schemas
--------------------------------------

Inspect the output struct field names and coefficient index layout for any spec
before feeding rows.

.. entries:: fields

Exporting specs as JSON
-----------------------

Serialize one or more specs into the JSON representation read by the Rust core
and command line.

.. entries:: json

Typed keyword sets
------------------

Shared keyword TypedDicts used for static type checking across spec builders.

.. automodule:: rheon._kwargs
   :members:
   :undoc-members:
