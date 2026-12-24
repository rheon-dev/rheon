# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **move** `breaks.rs` `Breaks::fold_factor`: `replace > with >=` on `(wn > 0.0 && wn.is_finite()).then_some(wn)`. On a quantile fit whose two groups hold different references (first row weight 1 with an indicator only, second row 1e100), a discounted w of 1e-300 has wn 0 in group 1; with z<0 the mutant pushes -0.0 for e[4] where the original pushes +0.0: the saved ring bytes differ in a sign bit. Nothing else moves. Tolerated, rounding.
- **move** `breaks/pit.rs` `chi2_ratio_as_normal`: `replace < with <=` on `let phi = if s.abs() < 0.5 {`. S1=1, Z2=0.49999999999999994 gives s=-0.5 (tie to even) and ratio=0.49999999999999994, so the forms give phi 0.1931471805599453 and ...454. phi then only picks the route at a*phi>700: at df=7248.358458773852 z is -37.41075905636976 against -37.41075905636977, 1.9e-16 relative. Tolerated, tie.
- **move** `dist_fit.rs` `DistFit::gamma_params`: `replace + with -` on `let mean_ln_x = lhi + llo;`. Kind below-error, not rounding: a shape moved by 6.5e-10 relative is no last bit. The entry's own argument is the below-error one: rounding mean_x alone moves s by 3e-3 there.
