Draft, for the owner (rule 5, tier (c); the number is the coordinator's to give):

A hundred-and-second, **to be granted by the user** (PLAN 982, a tree's perceptron leaf and the step a wild
target throws): with `leaf_model="perceptron"` and `leaf_standardize`, both defaults, a row whose step would
carry the leaf's prediction past the row's own target takes the step that reaches it. The step is
`alpha = a min(1, s / (s' a (1 + |z|^2)))`, where it was `a`: `s` and `s'` are the target's spread in the leaf before
and after the row, and `a` the implicit step. The old step was taken in units of `s` and read in units of `s'`, so
a target `D` off moved the prediction by about `D^2`. A change of definition (tier (c)); no field is added and no
schema moves.
What moves: in `hoeffding_tree_regressor`, `hat_regressor`, `amrules`, `arf_regressor` and
`online_bagging_regressor` over such a tree, from the first row a leaf overshoots on: the leaf's `bias` and
`weights`, the predictions served from it, and what is read from its errors: the choice between the leaf's mean and
its model, the leaf's residual spread and intervals, the drift tests on those residuals and so which subtree, rule
or tree is replaced, and every residual diagnostic of the spec.
What continues: a leaf that never overshoots, to the bit and to the byte; the leaf's means and spreads, which do not
read the step; unstandardized and ridge leaves; `leaf_prediction="mean"`. What restarts: nothing. A state goes on
from the fit it holds, one that a wild target has already thrown included: that fit comes back at the rate it did
before. There is no real alternative to offer for old states: keeping the old step for them would keep the fault,
and would need a mark in the file.
Measured on the leaf alone, 2,000 clean streams of three features, in the target's standard deviation: a state saved
at row 30 or 300 and continued under the new step, against this build's own run of the whole stream. More than half
never differ. At row 30 nine in ten are within 0.09 and ninety-nine in a hundred within 1.6; at row 100, 0.02 and
0.48; at row 300, 6e-4 and 0.014; at row 1,000 all are within 2e-6 and at row 2,000 within 3e-14. The largest at row
30 is 120: a leaf the old step had thrown on an ordinary row.
The relaxation: none. Every kept set of an earlier schema loads and continues to the bit under the new step: none
of those states overshoots after its load. Four bank fixtures of the current schema, which no release has carried,
were written with a leaf that overshoots before the save and are regenerated: `bank_hoeffding_tree`,
`bank_hoeffding_tree_leaves`, `bank_online_ensembles` and `bank_pinned`.
`crates/rheon-core/src/leaf_linear/overshoot_tests.rs` holds the step to its definition and the five models to an
error in proportion to the target.
