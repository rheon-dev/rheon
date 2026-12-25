Draft, for the owner (rule 5, tier (c); the number is the coordinator's to give):

The Nth, **to be granted by the user** (PLAN 982, a tree's perceptron leaf and the step a wild target throws): with
`leaf_model="perceptron"` and `leaf_standardize`, both defaults, a row whose step alone would carry the leaf's
prediction past the row's own target takes the step that would reach it:
`alpha = a min(1, s / (s' a (1 + |z|^2)))`, where it was `a`. `s` and `s'` are the target's spread in the leaf before
and after the row, and `a` the implicit step. The old step was taken in units of `s` and read in units of `s'`, so a
target `D` off moved the prediction by about `D^2`. A change of definition (tier (c)); no field is added and no
schema moves.
Which released states: those of 2.2.0 with a `hoeffding_tree_regressor` that serves linear leaves. `hat_regressor`,
`amrules`, `arf_regressor` and the online wrappers are in no released bank, and 2.1.0 has no linear leaf.
What moves, from the first row after the load on which a leaf's step is cut: the leaf's `bias` and `weights`, the
predictions served from it, and what is read from its errors: the choice between the leaf's mean and its model, the
leaf's residual spread and intervals, the drift tests on those residuals and so which subtree is replaced, and every
residual diagnostic of the spec.
What continues, to the bit and to the byte: a leaf until such a row; its means and spreads, which do not read the
step; unstandardized and ridge leaves; `leaf_prediction="mean"`. What restarts: nothing. A state goes on from the fit
it holds, one that a wild target has already thrown included: that fit comes back at the rate it did before.
The alternative: keep the old step for old states, behind a mark in the file. They would then go on as 2.2.0 does on
every row, and keep the fault: one target far off would still throw such a leaf by its square.
Measured on states that go on. 2,000 leaves each saved at row 5, 10, 30, 100, 300 and 1,000 of a clean stream (three
standard normal features, noise 0.5 on a signal of spread 2.3) under the old step, then fed 2,000 more rows under
each step: 12 of those saved at row 5 differ, by at most 0.78 of the target's spread, and none of the rest differs in
a bit. The nearest target that would have parted them on the next row, in the leaf's own spreads: for the first
hundredth of the states and for the median, 24 and 84 at row 30, 90 and 274 at row 300, 156 and 494 at row 1,000. The
review found the same on 8,000 leaf and 1,600 tree states of its own. The 2.2.0 wheel's file of the release probe
goes on under this build as under that wheel, to the bit (`tests/test_released_state.py`).
What a user may see worse: over a leaf's first 100 rows, 5.3% of 4,000 clean streams err by over 10% more than under
the old step and 4.5% by over 10% less (74% are equal); the review found 3 to 9%, 8 to 12% under unequal weights, and
14% of streams of the default tree worse over rows 20 to 100 after targets jump by 1,000 standard deviations and stay.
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
`crates/rheon-core/src/leaf_linear/overshoot_tests.rs` holds the step to its definition and the five models to an
error in proportion to the target.
