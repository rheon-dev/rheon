# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **move** `special.rs` `f_sf`: `replace < with <=` on `if x < 0.5 {`. Kind `below-error`, not `tie`: `f = 1` with `d1 = d2` reaches it at once. The two answers sit either side of the exact 1/2, each within its own error (3.7e-12 at d = 1e5, 2.5e-11 at 1e6), as `why` says.
- **move** `special.rs` `ln_gammainc`: `replace > with >=` on `while term > sum * f64::EPSILON * 0.5 {`. Kind `rounding`, not `tie`: `a = 1`, `x = 2^-52` meets it (the term is 2^-53, the sum 1). There the extra term changes no bit; elsewhere it is under half a unit of the sum, so one last-place move at most.
- **reason** `special.rs` `student_t_isf`: `replace < with <=` on `if eta < 1e-5 {`. The series is the closer only in the middle: at `df = 1e5`, `q = 1e-300` the two part by 3.1e-11 and the series is the worse (its tail 4e-8 off, the inverse 2e-12). It is below-error because `df` just above 1e5 already takes the series with that same error.
- **reason** `special.rs` `student_t_sf`: `replace * with +` on `let c3 = ta * (t10 - 11.0 * t8 + 14.0 * t6 + 6.0 * t4 - 3.0 * t2 - 15.0) / 384.0;`, columns [69]. The size is wrong: `- 3.0 + t2` moves the bracket by `4 t^2 - 3`, not `2 t^2 - 3`. Over `|t| <= 10` at `df = 5e5` the tail moves by up to 4.5 eps relative, not 1.9. Still far below the `2e-11` left out.
- **wrong** `special.rs` `ln_student_t_sf`: `replace || with &&` on `if t.is_nan() || df.is_nan() || df <= 0.0 || t < 0.0 {`, columns [19]. The why covers a NaN `t` alone. The mutant also lets a NaN `df` through, and `t = inf` returns before the tail is read: `ln_student_t_sf(f64::INFINITY, f64::NAN)` is NaN, the mutant `-inf` (both run).
