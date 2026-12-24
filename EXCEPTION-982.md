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
The relaxation: one frozen file, `v75/bank_hoeffding_tree_leaves` (a 2.2.0 bank whose tree names its linear leaves).
It loads and continues to the bit against its own frozen frames, but it keeps the fit its leaves were saved with,
and the current fixture of the same case is written under the new step, so what it saves is no longer that
fixture's bytes. Asked for: that it be held to tier (a) there, saved bytes that load back the same. The other kept
files with a tree (`bank_hoeffding_tree` of 72 and 75, `bank_pinned` of 75) are under the ninetieth already and
need nothing more.
To regenerate, on macOS arm64, the writer of every set: eight current fixtures.
`PRINT_STATE_FIXTURES=amrules,arf_regressor,online_bagging_amrules,online_bagging_regressor_hat_draws cargo test -p rheon-core --test state_fixtures`
`PRINT_STATE_FIXTURES=bank_hoeffding_tree,bank_hoeffding_tree_leaves,bank_online_ensembles,bank_pinned cargo test -p rheon-polars --test state_fixtures`
Tried on Linux with the check of one writer lifted, and put back: the four bank fixtures regenerated, every bank
fixture test passes but for the file named above. The four of rheon-core were not tried; no kept set has those cases.
The 2.2.0 wheel's own file of the release probe goes on under this build as under that wheel, to the bit
(`tests/test_released_state.py`).
`crates/rheon-core/src/leaf_linear/overshoot_tests.rs` holds the step to its definition and the five models to an
error in proportion to the target.
