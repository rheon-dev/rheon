# 1036: what a saved 2.2.0 state does (not for merging)

Nothing moves for values of any practical size. A `hoeffding_tree_classifier`
under `merit_preprune` whose feature values lie near 1e-162 (a pooled variance
under 1e-306 of the squared units) clips a value at the span's edge where 2.2.0
sometimes kept it: the sum of squares there has few bits, so the two edges lay
up to a few percent apart. No fixture or golden moves.
