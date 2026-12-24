# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **wrong** `calibration.rs` `Calibration::update`: `replace > with >=` on `if !(pred.is_finite() && y.is_finite() && w > 0.0) {`. EwCov::update at w=0 forms a*b*d = 0*inf = NaN where the deviation overflows. Calibration::new(): update(1,-1e308,1,1); update(2,-1e308,1,1); update(0,1e308,1,0). Original only ages: slope() is Some(0), state finite. Mutant: d=inf, co-moments NaN, slope() Some(NaN). One unit test kills it.
