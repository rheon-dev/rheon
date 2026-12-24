# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **move** `spec_ext.rs` `Spiegelhalter::update`: `replace > with >=` on `if !(pred.is_finite() && y.is_finite() && w > 0.0 && (0.0..=1.0).contains(&pred)) {`. `num` can be -0.0: update(0.2, 0.0, 1, 1) gives num -0.12, then a row at lam=0 (a gap of 1,100 half-lives) and w=0 makes it -0.0; the original keeps -0.0, the mutant adds +0.0 (y=1, pred=0.2) and holds +0.0. The state bytes differ by a zero's sign alone; `z` is None. Tolerated, rounding.
