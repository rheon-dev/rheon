``rheon.corr``
==============

.. automodule:: rheon.corr
   :no-members:

.. autodata:: rheon.corr.Z_CLIP

Repair and Fisher transforms
----------------------------

Project non-PSD matrices to the nearest correlation matrix, apply Ledoit-Wolf
shrinkage, and transform correlations to and from Fisher's ``z`` with standard
errors.

.. entries:: corr-matrix

Structure summaries
-------------------

Summarize correlation matrices via global or block equicorrelation, absorption
ratios, and leading eigenpairs.

.. entries:: corr-structure

Noise edges, scoring, and Epps correction
-----------------------------------------

Compare spectra against Marchenko-Pastur noise bounds, separate signal from
sampling noise, score predicted correlation matrices, and undo Epps
attenuation.

.. entries:: corr-noise
