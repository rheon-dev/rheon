# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **reason** `ewm_moments/layout.rs` `Summary::merge`: `replace > with >=` on `if a > 0.0 {`. Rounding holds, but not only for a mean of -0: add(m, lo, -0) rounds the pair afresh, so where |lo| is over half a step of m (0.6, 3.3 at equal weight: 1.9499999999999997 + 2.2e-16) the mean moves one ulp to 1.95. comp::add's own doc says so. Same number m + lo; one ulp in m, which the raw moments read.
